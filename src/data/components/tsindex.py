""" 
tsindex.py: The pytorch dataset for the TSIndex database in obspy. It's mainly used to do model batch inference.
"""
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Union

import numpy as np
import pandas as pd
import torch
from obspy import Stream, UTCDateTime
from obspy.clients.filesystem.tsindex import Client
from torch.utils.data import Dataset, get_worker_info

from src.data.transforms.stream_preprocess import StreamPreprocessTransform

_worker_clients: Dict[int, Client] = {}


class TSIndexDataset(Dataset):
    # seconds requested on each side of a window when stream_preprocess is on
    PREPROCESS_PAD_SEC = 60.0

    def __init__(
        self,
        inference_requirement_path: Path,
        inference_output_dir: Path,
        tsindex_database_path: Path,
        datapath_name_replace: Optional[list] = None,
        continuous_window_time_in_sec: float = 3600,
        transform: Optional[Callable] = None,
        stream_preprocess: Optional[StreamPreprocessTransform] = None,
        checkpoint_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.inference_output_dir = inference_output_dir
        self.tsindex_database_path = tsindex_database_path
        self.datapath_name_replace = datapath_name_replace
        self.transform = transform
        self.stream_preprocess = stream_preprocess
        self.checkpoint_path = checkpoint_path if checkpoint_path else None
        self.stream_to_tensor_transform = StreamToTensorTransform()

        self._processed_windows: Set[str] = set()
        if self.checkpoint_path and self.checkpoint_path.exists():
            self._load_checkpoint()

        # handle the inference requirement file
        requirement = pd.read_csv(inference_requirement_path, comment="#")
        requirement.sort_values(
            by=["network", "station", "start_time", "end_time"],
            ascending=[True, True, True, True],
        )

        self.all_inference_windows = []
        for _, row in requirement.iterrows():
            time_diff = UTCDateTime(row.end_time) - UTCDateTime(row.start_time)
            assert type(time_diff) == float
            steps = int(np.ceil(time_diff / continuous_window_time_in_sec))
            for istep in range(steps):
                start = (
                    UTCDateTime(row.start_time) + istep * continuous_window_time_in_sec
                )
                end = (
                    UTCDateTime(row.start_time)
                    + (istep + 1) * continuous_window_time_in_sec
                )
                key = self._window_key(row.network, row.station, start, end)
                if key not in self._processed_windows:
                    self.all_inference_windows.append(
                        (row.network, row.station, start, end)
                    )


    def _window_key(self, net: str, sta: str, start, end) -> str:
        """Unique key for a (net, sta, start, end) window."""
        return f"{net}.{sta}.{str(start)}.{str(end)}"


    def _load_checkpoint(self) -> None:
        """Load already-processed windows from checkpoint directory.
        """
        if not self.checkpoint_path:
            return
        dir_path = Path(self.checkpoint_path)
        if not dir_path.is_dir():
            return
        paths_to_load: List[Path] = []
        main_file = dir_path / "inference_checkpoint.txt"
        if main_file.exists():
            paths_to_load.append(main_file)
        for f in dir_path.glob("inference_checkpoint_*.txt"):
            paths_to_load.append(f)
        for path in paths_to_load:
            try:
                with open(path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            self._processed_windows.add(line)
            except (OSError, IOError):
                pass

    def add_processed_window(self, net: str, sta: str, start, end) -> None:
        """Record a window as processed (used only when writing from dataset; writer uses its own)."""
        key = self._window_key(net, sta, start, end)
        self._processed_windows.add(key)

    def __len__(self):
        return len(self.all_inference_windows)

    def _get_client(self) -> Client:
        """Get or create a Client, reusing per DataLoader worker when possible."""
        worker_info = get_worker_info()
        if worker_info is not None:
            wid = worker_info.id
            if wid not in _worker_clients:
                _worker_clients[wid] = Client(
                    database=str(self.tsindex_database_path),
                    datapath_replace=tuple(self.datapath_name_replace)
                    if self.datapath_name_replace
                    else None,
                )
            return _worker_clients[wid]
        return Client(
            database=str(self.tsindex_database_path),
            datapath_replace=tuple(self.datapath_name_replace)
            if self.datapath_name_replace
            else None,
        )

    def __getitem__(self, idx: int) -> dict:
        client = self._get_client()

        net, sta, start, end = self.all_inference_windows[idx]
        try:
            if self.stream_preprocess is not None:
                st = client.get_waveforms_bulk(
                    [
                        (
                            net,
                            sta,
                            "*",
                            "*",
                            start - self.PREPROCESS_PAD_SEC,
                            end + self.PREPROCESS_PAD_SEC,
                        )
                    ],
                    merge=None,
                )
            else:
                st = client.get_waveforms(net, sta, "*", "*", start, end)
        except Exception as e:
            error_log_file = self.inference_output_dir / "error.log"
            if not error_log_file.exists():
                error_log_file.touch()
                # write the header
                with open(error_log_file, "w") as f:
                    f.write("net,sta,start,end,stream_len,error_info\n")
            with open(error_log_file, "a") as f:
                f.write(f"{net},{sta},{start},{end},,{str(e)}\n")
            return {}

        if self.stream_preprocess is not None:
            st = self.stream_preprocess(st, starttime=start, endtime=end)

        if st is None or len(st) == 0:
            return {}

        if len(st) != 3:
            st.merge()
            if len(st) != 3:
                error_log_file = self.inference_output_dir / "error.log"
                if not error_log_file.exists():
                    error_log_file.touch()
                    # write the header
                    with open(error_log_file, "w") as f:
                        f.write("net,sta,start,end,stream_len,error_info\n")
                with open(error_log_file, "a") as f:
                    f.write(f"{net},{sta},{start},{end},{len(st)},\n")
                return {}

        # convert to tensor
        res = self.stream_to_tensor_transform(st)
        if res is None:
            raise Exception(
                f"Cannot find data for {net}.{sta} from {start} to {end} for RTZ or ENZ or 12Z components"
            )
        # now res has keys: ids, data, true_start
        res.update(
            {
                "net": net,
                "sta": sta,
                "start": str(start),
                "end": str(end),
            }
        )

        # use transform if provided to process res["data"]
        if self.transform:
            res["data"] = self.transform(res["data"])

        return res


class StreamToTensorTransform:
    def __init__(self) -> None:
        pass

    def __call__(self, stream: Stream) -> Optional[dict]:
        res = {
            "ids": [],
            "true_start": "",
            "data": None,
        }

        components = ["R", "T", "Z"]
        components_replace = ["E", "N", "Z"]
        components_replace2 = ["1", "2", "Z"]
        traces = []
        for i in range(3):
            trace = stream.select(component=components[i])
            if len(trace) == 0:
                trace = stream.select(component=components_replace[i])
            if len(trace) == 0:
                trace = stream.select(component=components_replace2[i])
            if len(trace) == 0:
                return None
            trace = trace[0]
            traces.append(trace)
            res["ids"].append(trace.id)
        # min_length = min(len(item) for item in traces)
        # there might be cases that the starting time is not aligned, so here we trim everything first
        true_start = max(item.stats.starttime for item in traces)
        true_end = min(item.stats.endtime for item in traces)
        for i in range(len(traces)):
            traces[i].trim(true_start, true_end)
        min_length = min(len(item) for item in traces)
        # curent min_time and max_time will be different with start and end (as having trim)
        # so we need to record to cut them later
        res["true_start"] = str(true_start)

        # convert to torch tensor with shape (3, min_length)
        data = torch.zeros((3, min_length))
        for i in range(3):
            data[i, :] = torch.from_numpy(traces[i].data[:min_length])
        res["data"] = data

        return res
