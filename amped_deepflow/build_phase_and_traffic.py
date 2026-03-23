#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AMPeD_DeepFlow → Task-2 精简版（以通信为中心；合并时间线与 collective 摘要）

输出：
  - traffic_edges.csv     : 按阶段的去重有向边（src,dst,bytes,msg_count,bytes_total_per_edge）
  - comm_by_phase.csv     : 单表汇总（phase 时间线 × collective 摘要）
      表头：phase_id,phase_name,start_s,end_s,duration_s,
            collective,parallelism,locality,degree,gpus,
            bytes_per_gpu_avg,bytes_per_gpu_max
  - baseline_summary.txt  : 训练一迭代的 compute/comm 占比与长尾阶段
  - raw_csv/              : 备份原始 per-GPU CSV

用法：
python build_phase_and_traffic.py --input <CFG_DIR> --out <OUT_DIR> --tolerance 1e-3 --dedup
"""

import argparse, os, re, glob, math
import pandas as pd

def read_config_summary(cfg_dir: str) -> dict:
    info = {}
    paths = sorted(glob.glob(os.path.join(cfg_dir, "*_config_summary.txt")))
    if not paths:
        return info
    text = open(paths[0], "r", encoding="utf-8", errors="ignore").read()

    def grab(key, cast=float):
        m = re.search(rf"^{re.escape(key)}\s*:\s*([0-9eE\.\-]+)", text, flags=re.M)
        if m:
            try: return cast(m.group(1))
            except: return m.group(1)
        return None

    info["DP"] = grab("data_parallel_degree", int)
    info["TP"] = grab("tensor_parallel_degree", int)
    info["PP"] = grab("pipeline_parallel_degree", int)
    info["NACC"] = int(grab("total_number_of_accelerators", float) or 0)
    return info

def read_gpu_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, quotechar="'", skipinitialspace=True)
    df = df.rename(columns={
        'Layer':'layer',
        'Type':'type',
        'start time':'start_s',
        'end time':'end_s',
        'duration':'duration_s',
        'Bytes to be transferred':'bytes',
        'Collective type':'collective',
        'Parallelism':'parallelism',
        'Locality':'locality',
        'Degree':'degree',
        'SRC':'src',
        'DEST':'dst'
    })
    # 数值化（不存在的列容错）
    for c in ['start_s','end_s','duration_s','bytes','degree','src','dst']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        else:
            df[c] = pd.NA
    df['phase_type'] = df['type'].str.lower()
    return df

def load_all_gpus(cfg_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(cfg_dir, "*_time_series_GPU_*.csv")))
    if not files:
        raise FileNotFoundError("未找到 *_time_series_GPU_*.csv")
    rows = []
    for f in files:
        m = re.search(r"_GPU_(\d+)\.csv$", f)
        gpu = int(m.group(1)) if m else None
        df = read_gpu_csv(f)
        df['gpu'] = gpu
        rows.append(df)
    return pd.concat(rows, ignore_index=True).sort_values(['start_s','gpu']).reset_index(drop=True)

# 用最小编号 GPU 的时间线作为全局 phase 序列（compute+comm）
def build_phase_index(df_all: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    g0 = df_all['gpu'].min()
    base = df_all[df_all['gpu']==g0][['layer','phase_type','start_s','end_s']].copy()
    base['phase_id'] = range(len(base))
    base['duration_s'] = base['end_s'] - base['start_s']
    base.rename(columns={'layer':'phase_name'}, inplace=True)

    # 吸收其它 GPU 的轻微偏差：同名且时间在容差内 → 取全局 min/max
    merged = []
    for _, r in base.iterrows():
        name, s0, e0 = r['phase_name'], r['start_s'], r['end_s']
        hit = df_all[(df_all['layer']==name) &
                     (df_all['start_s']>=s0-tolerance) &
                     (df_all['end_s']<=e0+tolerance)]
        if len(hit)==0:
            hit = df_all[df_all['layer']==name]
        start = min([s0] + hit['start_s'].dropna().tolist()) if len(hit)>0 else s0
        end   = max([e0] + hit['end_s'].dropna().tolist()) if len(hit)>0 else e0
        merged.append({
            'phase_id': int(r['phase_id']),
            'phase_name': name,
            'phase_type': r['phase_type'],
            'start_s': float(start),
            'end_s': float(end),
            'duration_s': float(end-start)
        })
    return pd.DataFrame(merged)

# 将 comm 记录映射到唯一 phase_id：名字一致且起始时间最接近（限容差）
def map_comm_to_phase_id(comm_df: pd.DataFrame, phase_index: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    cand = phase_index[['phase_id','phase_name','start_s']].rename(
        columns={'phase_name':'layer','start_s':'phase_start'}
    )
    tmp = comm_df.merge(cand, on='layer', how='left')
    tmp['start_gap'] = (tmp['start_s'] - tmp['phase_start']).abs()
    tmp = (tmp.sort_values(['gpu','layer','start_gap'])
              .groupby(['gpu','layer','start_s','end_s'], as_index=False)
              .first())
    return tmp[tmp['start_gap']<=tolerance].copy()

def build_outputs(df_all: pd.DataFrame, phase_index: pd.DataFrame, tolerance: float, dedup: bool):
    comm = df_all[df_all['phase_type']=='comm'].copy()
    if len(comm)==0:
        raise RuntimeError("该配置没有通信相位（phase_type == 'comm'）。")

    comm_mapped = map_comm_to_phase_id(comm, phase_index, tolerance)

    rec = comm_mapped[['phase_id','layer','gpu','bytes','collective','parallelism','locality','degree','src','dst']].copy()
    rec = rec.rename(columns={'layer':'phase_name','bytes':'bytes_per_gpu'})

    # 强制整型列（缺失用 NA）
    for c in ['degree','src','dst','phase_id','gpu']:
        if c in rec.columns:
            rec[c] = pd.to_numeric(rec[c], errors='coerce').round().astype('Int64')

    # 1) traffic_edges（去重聚合）
    gb_cols = ['phase_id','phase_name','src','dst','degree','collective','parallelism','locality']
    if dedup:
        edges = (rec.groupby(gb_cols, dropna=False)
                    .agg(bytes_per_gpu=('bytes_per_gpu','max'),
                         msg_count=('gpu','size'))
                    .reset_index())
    else:
        edges = rec.copy()
        edges['msg_count'] = 1
        edges = (edges.groupby(gb_cols + ['bytes_per_gpu'], dropna=False)
                      .agg(msg_count=('msg_count','sum'))
                      .reset_index())

    # bytes_total_per_edge = 该边在本 phase 出现的消息条数 × 每条消息的 per-GPU 字节
    edges['bytes_total_per_edge'] = (edges['msg_count'] * edges['bytes_per_gpu']).fillna(0).round().astype('Int64')

    # 2) 相位级 per-GPU 摘要
    per_gpu_bytes = (rec.groupby(['phase_id','phase_name','gpu','collective','parallelism','locality','degree'], dropna=False)
                        .agg(bytes_per_gpu=('bytes_per_gpu','sum'))
                        .reset_index())
    coll = (per_gpu_bytes.groupby(['phase_id','phase_name','collective','parallelism','locality','degree'], dropna=False)
              .agg(gpus=('gpu','nunique'),
                   bytes_per_gpu_avg=('bytes_per_gpu','mean'),
                   bytes_per_gpu_max=('bytes_per_gpu','max'))
              .reset_index())

    # 3) 通信相位时间线（只取 comm）
    comm_time = phase_index[phase_index['phase_type']=='comm'][['phase_id','phase_name','start_s','end_s','duration_s']].copy()

    # 4) 合成一张表：时间线 × 摘要
    merged = coll.merge(comm_time, on=['phase_id','phase_name'], how='left')
    merged = merged[['phase_id','phase_name','start_s','end_s','duration_s',
                     'collective','parallelism','locality','degree','gpus',
                     'bytes_per_gpu_avg','bytes_per_gpu_max']]
    for c in ['phase_id','degree','gpus']:
        merged[c] = pd.to_numeric(merged[c], errors='coerce').astype('Int64')

    return edges, merged, rec

def write_summary(out_dir: str, phase_index: pd.DataFrame, rec_for_bytes: pd.DataFrame):
    comp = phase_index[phase_index['phase_type']=='compute']['duration_s'].sum()
    comm = phase_index[phase_index['phase_type']=='comm']['duration_s'].sum()
    total = comp + comm

    long_by_time = (phase_index[phase_index['phase_type']=='comm']
                    .sort_values('duration_s', ascending=False)
                    .head(10))[['phase_id','phase_name','duration_s']]

    heavy = (rec_for_bytes.groupby(['phase_id','phase_name'], dropna=False)
             .agg(bytes_per_gpu_max=('bytes_per_gpu','max'))
             .reset_index()
             .sort_values('bytes_per_gpu_max', ascending=False)
             .head(10))

    lines = []
    lines.append("# Baseline summary")
    lines.append(f"Total compute time (s): {comp:.6f}")
    lines.append(f"Total comm time    (s): {comm:.6f}")
    if total and total>0:
        lines.append(f"Comm ratio: {comm/total:.4%}, Compute ratio: {comp/total:.4%}")
    lines.append("\nTop-10 long comm phases (by duration):")
    for _, r in long_by_time.iterrows():
        lines.append(f"  - [{int(r['phase_id'])}] {r['phase_name']} : {r['duration_s']:.6f}s")
    lines.append("\nTop-10 heavy comm phases (by bytes per GPU):")
    for _, r in heavy.iterrows():
        lines.append(f"  - [{int(r['phase_id'])}] {r['phase_name']} : {int(r['bytes_per_gpu_max'])} bytes/GPU")

    with open(os.path.join(out_dir, "baseline_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="配置目录，例如 .../output_files/DP_2_1_TP_1_1_PP_1_1_2")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--tolerance", type=float, default=1e-3, help="跨 GPU 的相位对齐容差（秒）")
    ap.add_argument("--dedup", action="store_true", help="对 (phase_id, src, dst, ...) 去重聚合为单条边")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 备份原始 CSV
    raw_out = os.path.join(args.out, "raw_csv")
    os.makedirs(raw_out, exist_ok=True)
    for f in glob.glob(os.path.join(args.input, "*_time_series_GPU_*.csv")):
        bn = os.path.basename(f)
        dst = os.path.join(raw_out, bn)
        if not os.path.exists(dst):
            try:
                import shutil; shutil.copyfile(f, dst)
            except Exception:
                pass

    _ = read_config_summary(args.input)  # 目前未使用，保留接口
    df_all = load_all_gpus(args.input)
    phase_index = build_phase_index(df_all, args.tolerance)

    edges, comm_by_phase, rec = build_outputs(df_all, phase_index, args.tolerance, args.dedup)

    edges.to_csv(os.path.join(args.out, "traffic_edges.csv"), index=False)
    comm_by_phase.to_csv(os.path.join(args.out, "comm_by_phase.csv"), index=False)

    write_summary(args.out, phase_index, rec)

    print(f"[OK] 输出到: {args.out}")
    print("  - traffic_edges.csv")
    print("  - comm_by_phase.csv")
    print("  - baseline_summary.txt")

if __name__ == "__main__":
    main() 