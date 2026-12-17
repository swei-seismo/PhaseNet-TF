"""ObsPy Stream preprocessing for waveform inference."""

from functools import cmp_to_key
from typing import Callable, List, Optional, Tuple

import numpy as np
from obspy import Stream, Trace, UTCDateTime


def _diff(a: int, b: int) -> float:
    """Seconds between two ns times, rounded to the microsecond."""
    return round((a - b) / 1e9, 6)


def _end_ns(start: int, npts: int, delta: float) -> int:
    """Time of the last sample in ns."""
    return start + int(round((npts - 1) * delta * 1e9))


def _sort_by_time(items: List, start: Callable, end: Callable) -> List:
    """Sort by start, then end time, ignoring sub-microsecond differences."""
    for get in (end, start):
        items = sorted(items, key=cmp_to_key(
            lambda a, b: (_diff(get(a), get(b)) > 0) - (_diff(get(a), get(b)) < 0)
        ))
    return items


def _cut_tail(parts: List[np.ndarray], cut: int) -> None:
    """Drop the last `cut` samples from a list of arrays."""
    while cut and cut >= len(parts[-1]):
        cut -= len(parts.pop())
    if cut:
        parts[-1] = parts[-1][:-cut]


class StreamPreprocessTransform:
    """Preprocess an ObsPy Stream for PhaseNet inference.

    Detrend, taper, resample, merge, trim to the window and pad missing
    channels. Gaps and NaN/inf values become 0.
    """

    def __init__(
        self,
        sampling_rate: float = 100.0,
        taper_max_percentage: float = 0.002
    ) -> None:
        self.sampling_rate = sampling_rate
        self.taper_max_percentage = taper_max_percentage

    def __call__(
        self,
        st: Stream,
        starttime: Optional[float] = None,
        endtime: Optional[float] = None
    ) -> Optional[Stream]:
        if st is None or len(st) == 0:
            return None

        self._detrend_and_taper(st)

        st = self._interpolate(st)
        if len(st) == 0:
            return None

        st = self._merge(st)
        self._clean_data_arrays(st)

        if starttime is not None and endtime is not None:
            st.trim(starttime, endtime, pad=True, fill_value=0)

        if all(not np.any(tr.data) for tr in st):
            return None

        self._pad_missing_channels(st)
        st.sort()

        return st


    def _detrend_and_taper(self, st: Stream) -> None:
        """Remove mean and linear trend, then apply a Hann taper, in place."""
        for tr in st:
            if np.ma.is_masked(tr.data):
                raise ValueError("Cannot preprocess a trace with gaps.")
            data = np.array(tr.data, dtype=np.float64)
            npts = len(data)

            data -= data.mean()
            if npts > 1:
                x = np.arange(npts) - (npts - 1) / 2.0
                data -= x * (x @ data / (x @ x))

            wlen = min(int(self.taper_max_percentage * npts), npts // 2)
            if wlen:
                window = np.hanning(2 * wlen if 2 * wlen == npts else 2 * wlen + 1)
                data[:wlen] *= window[:wlen]
                data[-wlen:] *= window[-wlen:]

            tr.data = data


    def _interpolate(self, st: Stream) -> Stream:
        """Resample stream. Removes traces that fail interpolation."""
        need_interpolate = any(
            tr.stats.sampling_rate != self.sampling_rate for tr in st
        )
        if need_interpolate:
            for tr in list(st):
                try:
                    self._interpolate_trace(tr)
                except Exception:
                    st.remove(tr)
        return st


    def _interpolate_trace(self, tr: Trace) -> None:
        """Resample one trace in place with weighted average slopes."""
        y = np.asarray(tr.data, dtype=np.float64)
        n = len(y)
        if n < 2:
            raise ValueError("Need at least two samples to interpolate.")
        start = tr.stats.starttime.timestamp
        old_dt = tr.stats.delta
        dt = 1.0 / self.sampling_rate
        npts = int(np.floor((tr.stats.endtime.timestamp - start) / dt)) + 1
        times = np.linspace(start, start + dt * (npts - 1), npts)

        m = np.diff(y) / old_dt
        w = np.abs(m)
        # flat traces give NaN here; they are set to 0 later
        with np.errstate(divide="ignore", invalid="ignore"):
            w = 1.0 / np.clip(w, np.spacing(1), w.max())
            slope = np.empty(n)
            slope[0], slope[-1] = m[0], m[-1]
            slope[1:-1] = (w[:-1] * m[:-1] + w[1:] * m[1:]) / (w[:-1] + w[1:])
        slope[1:-1][np.diff(np.sign(m)).astype(bool)] = 0.0

        # cubic Hermite interpolation
        pos = (times - start) / old_dt
        i = np.minimum(pos.astype(np.int64), n - 1)
        j = np.minimum(i + 1, n - 1)
        t = pos - i
        y0, y1 = y[i], y[j]
        d0, d1 = old_dt * slope[i], old_dt * slope[j]
        dy = y1 - y0
        out = y0 + t * (d0 + t * ((3 * dy - 2 * d0 - d1) + t * (d0 + d1 - 2 * dy)))

        tr.data = np.where(t == 0, y0, out)
        tr.stats.sampling_rate = self.sampling_rate
        tr.stats.starttime = UTCDateTime(start)


    def _merge(self, st: Stream) -> Stream:
        """Merge traces of the same id; gaps repeat the latest value.

        Traces of one id must share sampling rate and dtype.
        """
        groups = {}
        for tr in st:
            if tr.stats.npts:
                groups.setdefault(tr.id, []).append(tr)

        merged = []
        for key in sorted(groups, key=lambda k: k.split(".")):
            traces = _sort_by_time(
                groups[key],
                lambda tr: tr.stats.starttime.ns,
                lambda tr: tr.stats.endtime.ns,
            )
            stats = traces[0].stats.copy()
            chunks = self._join_adjacent(traces)
            start, data = self._join_chunks(chunks, stats.sampling_rate, stats.delta)

            trace = Trace(header=stats)
            trace.data = data
            trace.stats.starttime = UTCDateTime(ns=start)
            merged.append(trace)

        return Stream(merged)


    def _join_adjacent(self, traces: List[Trace]) -> List[list]:
        """Group sorted traces into [start_ns, arrays, npts] chunks.

        Joins traces that are adjacent, or overlap with identical samples.
        """
        first = traces[0]
        rate, delta = first.stats.sampling_rate, first.stats.delta
        step = int(round(delta * 1e9))

        chunks = [[first.stats.starttime.ns, [first.data], first.stats.npts]]
        for tr in traces[1:]:
            chunk = chunks[-1]
            chunk_start, parts, npts = chunk
            start, data = tr.stats.starttime.ns, tr.data
            end = _end_ns(chunk_start, npts, delta)

            # snap a nearly aligned trace onto the chunk's sample grid
            gap = _diff(start, end + step)
            if gap <= 0.01 * delta:
                misalignment = (gap % delta) / delta
                if misalignment != 0 and (misalignment <= 0.01 or misalignment >= 0.99):
                    samples = round(_diff(start, chunk_start) / delta)
                    start = chunk_start + int(round(samples * delta * 1e9))

            if _diff(start, end) <= 0:  # overlap
                shift = ((start / 1e9 - chunk_start / 1e9) % delta) / delta
                if min(shift, 1 - shift) < 0.01:
                    offset = int(np.floor(_diff(start, chunk_start) * rate + 0.5))
                    overlap = npts - offset
                    length = min(overlap, len(data))
                    existing = np.concatenate(parts)[offset:offset + length]
                    if np.array_equal(existing, data[:length]):
                        if len(data) > overlap:
                            _cut_tail(parts, overlap)
                            parts.append(data)
                            chunk[2] = offset + len(data)
                        continue
            elif _diff(start, end + step) == 0:  # adjacent
                parts.append(data)
                chunk[2] += len(data)
                continue
            chunks.append([start, [data], len(data)])

        return chunks


    def _join_chunks(
        self, chunks: List[list], rate: float, delta: float
    ) -> Tuple[int, np.ndarray]:
        """Join chunks into one array and return it with its start time in ns.

        In an overlap the later chunk wins, unless the earlier one contains it.
        """
        chunks = _sort_by_time(
            chunks,
            lambda c: c[0],
            lambda c: _end_ns(c[0], c[2], delta),
        )
        first_start, parts, npts = chunks[0]
        parts = list(parts)
        for start, chunk_parts, chunk_npts in chunks[1:]:
            end = _end_ns(first_start, npts, delta)
            # missing samples (negative: overlap), rounding half away from zero
            x = _diff(start, end) * rate
            gap = max(int(np.floor(abs(x) + 0.5) * np.sign(x)) - 1, -npts)
            if gap < 0:
                if _diff(end, _end_ns(start, chunk_npts, delta)) >= 0:
                    continue
                _cut_tail(parts, -gap)
            elif gap > 0:
                parts.append(np.full(gap, parts[-1][-1]))
            parts.extend(chunk_parts)
            npts += gap + chunk_npts

        return first_start, np.concatenate(parts)


    def _pad_missing_channels(self, st: Stream) -> None:
        """Add zero traces for missing Z, E (or 1) and N (or 2) components."""
        channels = {tr.stats.channel[-1] for tr in st}
        if len(channels) >= 3:
            return

        template = st[0].copy()
        template.data = np.zeros_like(template.data, dtype=np.float64)
        for component, aliases in (("Z", "Z"), ("E", "E1"), ("N", "N2")):
            if not channels.intersection(aliases):
                trace = template.copy()
                trace.stats.channel = trace.stats.channel[:-1] + component
                st.append(trace)


    def _clean_data_arrays(self, st: Stream) -> None:
        """Replace NaN and inf with 0."""
        for tr in st:
            tr.data = np.nan_to_num(tr.data, nan=0, posinf=0, neginf=0)
