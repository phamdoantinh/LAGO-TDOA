"""Raw CSV rows -> packets (doc 2.1-2.4)."""
import numpy as np
import pandas as pd

from ..config import CIR_AFTER, CIR_BEFORE, CIR_LEN, MAX_SYNC_LAG


def norm_hex(value):
    return "0x" + str(value).strip().upper().replace("0X", "")


def read_anchors(folder):
    table = pd.read_csv(folder / "AnchorsIIoT-28march23.csv")
    table["hex"] = table["hex"].map(norm_hex)
    return table.set_index("hex")[["x", "y", "z"]].astype(float) / 1000.0


def load_valid(folder):
    """doc 2.1: keep rows whose clock is trusted: flag M, flag X, or no flag with 1..5 missed sync frames."""
    cols = ["Logtime", "nuc_information", "ts", "superframe", "sync", "anchor", "fp_index", "cir_offset", "cir_length", "rx_power", "fp_power", "cir"]
    df = pd.read_csv(folder / "processed_full.csv", usecols=cols, low_memory=False)
    df["anchor"] = df["anchor"].map(norm_hex)
    df["flag"] = df["nuc_information"].astype(str).str.extract(r"@[\d.]+\s?(.*)$")[0].fillna("").str.strip()
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts", "superframe", "sync", "fp_index", "Logtime"])
    for col in ("superframe", "sync", "ts"):
        df[col] = df[col].astype(np.int64)
    df = df.drop(columns=["nuc_information"])
    lag = (df["superframe"] - df["sync"]) % 256
    flag = df["flag"]
    ok = flag.str.startswith("M") | flag.str.startswith("X") | ((flag == "") & lag.between(1, MAX_SYNC_LAG))
    return df[ok]


def group_packets(df):
    """doc 2.2: one tag transmission = one superframe; repeated superframe numbers are split by > 0.5 s gaps."""
    df = df.sort_values(["superframe", "Logtime"]).reset_index(drop=True)
    first = df.groupby("superframe")["Logtime"].transform("min")
    epoch = ((df["Logtime"] - first) // 0.5).astype(np.int64)
    df["packet"] = df.groupby(["superframe", epoch], sort=False).ngroup()
    return df.sort_values(["packet", "ts"]).drop_duplicates(["packet", "anchor"], keep="first")


def decode_cir(hex_strings, fp_index, cir_offset):
    """doc 2.4: |I + jQ| of the 300-sample accumulator, min-max per CIR, 50 samples before / 100 after the first path."""
    n = len(hex_strings)
    out = np.zeros((n, CIR_LEN), np.float32)
    for start in range(0, n, 20000):
        block = hex_strings[start:start + 20000]
        width = int(max(len(s) for s in block))
        padded = [s if len(s) == width else s.ljust(width, "0") for s in block]
        raw = np.frombuffer(bytes.fromhex("".join(padded)), dtype="<i2").reshape(len(block), -1, 2).astype(np.float32)
        amp = np.hypot(raw[..., 0], raw[..., 1])
        lo, hi = amp.min(1, keepdims=True), amp.max(1, keepdims=True)
        amp = (amp - lo) / np.maximum(hi - lo, 1e-9)
        first = np.floor(fp_index[start:start + len(block)]).astype(int) - cir_offset[start:start + len(block)].astype(int) - CIR_BEFORE
        cols = first[:, None] + np.arange(CIR_LEN)[None, :]
        inside = (cols >= 0) & (cols < amp.shape[1])
        out[start:start + len(block)] = np.where(inside, np.take_along_axis(amp, np.clip(cols, 0, amp.shape[1] - 1), 1), 0.0)
    return out
