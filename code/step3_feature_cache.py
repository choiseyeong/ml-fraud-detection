"""C 실험용 피처 캐시 (로컬 전용). 전체 데이터로 계산 → processed/{kind}_{name}.parquet

snd9  : features.make_sender_features (main)
sndv2 : features.make_sender_features_v2 (C, 이번 추가)
rcv   : features.make_receiver_features (main, 이체만)
flow  : origin/d/flow-features 의 make_flow_features (머지 안 함, git show로 꺼낸 파일, 이체만)
"""
from __future__ import annotations
import argparse, importlib.util, os, sys, time
import pandas as pd
from common import PROCESSED_DIR
from preprocess import to_common_format
import features

FLOW_SRC = os.environ.get("DFLOW_SRC")


def _flow_fn():
    spec = importlib.util.spec_from_file_location("features_dflow", FLOW_SRC)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.make_flow_features


def get(kind: str, name: str, common: pd.DataFrame | None = None, raw: pd.DataFrame | None = None):
    path = PROCESSED_DIR / f"{kind}_{name}_features.parquet"
    if path.exists():
        return pd.read_parquet(path)
    if common is None:
        raw = raw if raw is not None else pd.read_parquet(PROCESSED_DIR / f"{kind}_raw.parquet")
        common = to_common_format(raw, kind)
    fn = {"snd": features.make_sender_features, "sndv2": features.make_sender_features_v2,
          "rcv": features.make_receiver_features}.get(name) or _flow_fn()
    t = time.time()
    out = fn(common)
    assert out.index.equals(common.index)
    out.to_parquet(path)
    print(f"  {kind}/{name}: {out.shape} {time.time() - t:.0f}s → {path.name}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="transfer")
    ap.add_argument("--names", nargs="+", default=["snd", "sndv2", "rcv", "flow"])
    a = ap.parse_args()
    raw = pd.read_parquet(PROCESSED_DIR / f"{a.kind}_raw.parquet")
    common = to_common_format(raw, a.kind)
    for nm in a.names:
        get(a.kind, nm, common)
