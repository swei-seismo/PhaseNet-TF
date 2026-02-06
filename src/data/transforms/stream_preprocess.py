"""
stream_preprocess.py: ObsPy Stream preprocessing for waveform inference.

This module intentionally contains only the reusable preprocessing transform.
"""

from typing import Optional

import numpy as np
from obspy import Stream


class StreamPreprocessTransform:
    """Preprocess ObsPy Stream for PhaseNet/ML inference.

    Pipeline:
    - detrend (linear, demean)
    - taper (Hann)
    - interpolate to target sampling rate
    - merge traces
    - fill masked arrays and convert to standard ndarray
    - replace NaN/inf with 0
    - trim to time window
    - pad missing channels (Z, E, N)
    """

    def __init__(
        self,
        sampling_rate: float = 100.0,
        taper_max_percentage: float = 0.002,
        taper_type: str = "hann"
    ) -> None:
        self.sampling_rate = sampling_rate
        self.taper_max_percentage = taper_max_percentage
        self.taper_type = taper_type

    def __call__(
        self,
        st: Stream,
        starttime: Optional[float] = None,
        endtime: Optional[float] = None
    ) -> Optional[Stream]:
        if st is None or len(st) == 0:
            return None

        st.detrend("linear")
        st.detrend("demean")
        st.taper(max_percentage=self.taper_max_percentage, type=self.taper_type)

        st = self._interpolate(st)
        if st is None or len(st) == 0:
            return None

        st.merge(method=1, fill_value="latest")

        self._clean_data_arrays(st)

        if starttime is not None and endtime is not None:
            st.trim(starttime, endtime, pad=True, fill_value=0)

        if st is None or len(st) == 0:
            return None

        if all(not np.any(tr.data) for tr in st):
            return None

        st = self._pad_missing_channels(st)
        st.sort()

        return st


    def _interpolate(self, st: Stream) -> Stream:
        """Resample stream. Removes traces that fail interpolation."""
        need_interpolate = any(
            tr.stats.sampling_rate != self.sampling_rate for tr in st
        )
        if need_interpolate:
            try:
                st.interpolate(sampling_rate=self.sampling_rate)
            except Exception:
                for tr in list(st):
                    try:
                        tr.interpolate(sampling_rate=self.sampling_rate)
                    except Exception:
                        st.remove(tr)
        return st


    def _pad_missing_channels(self, st: Stream) -> Stream:
        """Pad missing Z, E, N (or 1, 2, Z) components with zero traces."""

        channels = {tr.stats.channel[-1] for tr in st}
        
        if len(channels) < 3:
            template = st[0].copy()
            template.data = np.zeros_like(template.data, dtype=np.float64)

            if "Z" not in channels:
                trz = template.copy()
                trz.stats.channel = trz.stats.channel[:-1] + "Z"
                st.append(trz)

            if "E" not in channels and "1" not in channels:
                tre = template.copy()
                tre.stats.channel = tre.stats.channel[:-1] + "E"
                st.append(tre)

            if "N" not in channels and "2" not in channels:
                trn = template.copy()
                trn.stats.channel = trn.stats.channel[:-1] + "N"
                st.append(trn)

        return st


    def _clean_data_arrays(self, st: Stream) -> Stream:
        """
        Converts MaskedArrays to ndarrays and handles NaN/Inf.
        Ensures output is always a standard numpy array.
        """
        for i in range(len(st)):
            data = st[i].data

            if np.ma.is_masked(data):
                data = data.filled(0)

            if not isinstance(data, np.ndarray):
                data = np.asarray(data)

            if not np.isfinite(data).all():
                data = np.nan_to_num(
                    data, nan=0, posinf=0, neginf=0
                )

            st[i].data = data
        return st