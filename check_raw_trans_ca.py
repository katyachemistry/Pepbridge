#!/usr/bin/env python3
"""
check_raw_trans_ca.py

Inspect raw diffusion samples (.pt) before full-atom reconstruction.
Computes consecutive CA–CA distances directly from samples['trans'] on the
generated peptide region (batch['generate_mask']).

If CA–CA distances are already impossible here, the problem is in the sampled
residue frames (trans/rot), not side-chain reconstruction.

Usage:
  python check_raw_trans_ca.py path/to/1aze_B.pt
  python check_raw_trans_ca.py path/to/seed_folder/          # all *.pt in folder
  python check_raw_trans_ca.py path/to/run/ --subdir 123123

Writes CSV (and JSON summary) into the directory passed on the command line:
  raw_trans_ca_summary.csv   one row per structure (.pt file)
  raw_trans_ca_samples.csv   one row per diffusion sample
  raw_trans_ca_links.csv     one row per consecutive CA–CA link
  raw_trans_ca_summary.json  same summary rows as JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

# Match analyze_pdb_geometry.py reference values.
IDEAL_CA_CA = 3.80
DEFAULT_CA_CA_TOL = 0.50

SUMMARY_CSV = 'raw_trans_ca_summary.csv'
SAMPLES_CSV = 'raw_trans_ca_samples.csv'
LINKS_CSV = 'raw_trans_ca_links.csv'
SUMMARY_JSON = 'raw_trans_ca_summary.json'


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Check consecutive CA–CA distances in raw .pt samples (pre-reconstruction).',
    )
    p.add_argument(
        'path',
        type=Path,
        help='A .pt file, a seed folder of *.pt files, or a run root with seed subdirs.',
    )
    p.add_argument(
        '--subdir',
        type=str,
        default=None,
        help='Subfolder under PATH with .pt files (default: auto-detect).',
    )
    p.add_argument(
        '--ca-ca-tol',
        type=float,
        default=DEFAULT_CA_CA_TOL,
        help=f'Allowed |CA–CA − {IDEAL_CA_CA}| before flagging bad (default: {DEFAULT_CA_CA_TOL}).',
    )
    p.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Directory for CSV/JSON output (default: the path argument, or its parent for a .pt file).',
    )
    p.add_argument(
        '--quiet',
        action='store_true',
        help='Only print output file paths and final counts.',
    )
    return p.parse_args()


def output_directory(path: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir.resolve()
    path = path.resolve()
    if path.is_file():
        return path.parent
    return path


def _pt_names(directory: Path) -> List[str]:
    return sorted(
        f.stem for f in directory.iterdir()
        if f.suffix == '.pt' and f.is_file()
    )


def resolve_pt_sources(root: Path, subdir: str | None = None) -> List[Tuple[Path, str]]:
    root = root.resolve()
    if root.is_file() and root.suffix == '.pt':
        return [(root.parent, root.stem)]

    if subdir:
        path = root / subdir
        if not path.is_dir():
            raise FileNotFoundError(f'--subdir not found: {path}')
        return [(path, subdir)]

    if _pt_names(root):
        label = root.name or 'samples'
        return [(root, label)]

    sources: List[Tuple[Path, str]] = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and _pt_names(entry):
            sources.append((entry, entry.name))
    if sources:
        return sources

    legacy = root / 'Sample1'
    if legacy.is_dir() and _pt_names(legacy):
        return [(legacy, 'Sample1')]

    raise FileNotFoundError(
        f'No .pt samples found under {root}. '
        'Pass a .pt file, a seed folder, or a run root with seed subdirectories.'
    )


def contiguous_true_segments(mask: torch.Tensor) -> List[Tuple[int, int]]:
    """Return [start, end) index ranges where mask is True."""
    idx = torch.where(mask)[0].tolist()
    if not idx:
        return []
    segments: List[Tuple[int, int]] = []
    start = idx[0]
    prev = idx[0]
    for i in idx[1:]:
        if i == prev + 1:
            prev = i
            continue
        segments.append((start, prev + 1))
        start = i
        prev = i
    segments.append((start, prev + 1))
    return segments


def consecutive_ca_ca(trans: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """CA–CA distances for residues [start, end). Returns shape (end - start - 1,)."""
    ca = trans[start:end]
    return torch.linalg.norm(ca[1:] - ca[:-1], dim=-1)


def analyze_sample_dict(
    sample: Dict,
    *,
    ca_ca_tol: float,
    source_file: str,
    complex_id: str,
    source_label: str,
    chunk_idx: int,
) -> Tuple[List[dict], List[dict]]:
    batch = sample['batch']
    trans = sample['trans']
    trans_gt = sample.get('trans_1')
    generate_mask = batch['generate_mask']

    n_batch, _, _ = trans.shape
    link_rows: List[dict] = []
    summary_rows: List[dict] = []

    for b in range(n_batch):
        segments = contiguous_true_segments(generate_mask[b])
        all_dists: List[float] = []
        all_gt_dists: List[float] = []
        bad_count = 0

        for seg_start, seg_end in segments:
            seg_len = seg_end - seg_start
            if seg_len < 2:
                continue
            dists = consecutive_ca_ca(trans[b], seg_start, seg_end)
            gt_dists = (
                consecutive_ca_ca(trans_gt[b], seg_start, seg_end)
                if trans_gt is not None else None
            )

            for i, d in enumerate(dists.tolist()):
                res_i = seg_start + i
                res_j = seg_start + i + 1
                dev = abs(d - IDEAL_CA_CA)
                is_bad = dev > ca_ca_tol
                if is_bad:
                    bad_count += 1
                all_dists.append(d)

                gt_d = None
                gt_dev = None
                if gt_dists is not None:
                    gt_d = float(gt_dists[i].item())
                    all_gt_dists.append(gt_d)
                    gt_dev = abs(gt_d - IDEAL_CA_CA)

                link_rows.append({
                    'source_label': source_label,
                    'file': source_file,
                    'id': complex_id,
                    'chunk': chunk_idx,
                    'sample': b,
                    'res_i': res_i,
                    'res_j': res_j,
                    'CA_CA': d,
                    'CA_CA_abs_dev': dev,
                    'CA_CA_bad': is_bad,
                    'GT_CA_CA': gt_d,
                    'GT_CA_CA_abs_dev': gt_dev,
                })

        n_links = len(all_dists)
        if n_links == 0:
            summary_rows.append({
                'source_label': source_label,
                'file': source_file,
                'id': complex_id,
                'chunk': chunk_idx,
                'sample': b,
                'n_generated': int(generate_mask[b].sum().item()),
                'n_links': 0,
                'CA_CA_min': None,
                'CA_CA_max': None,
                'CA_CA_mean': None,
                'CA_CA_rms_dev': None,
                'bad_CA_CA_count': 0,
                'GT_CA_CA_mean': None,
                'verdict': 'no_peptide_links',
            })
            continue

        devs = [abs(d - IDEAL_CA_CA) for d in all_dists]
        rms_dev = (sum(d * d for d in devs) / n_links) ** 0.5
        gt_mean = sum(all_gt_dists) / len(all_gt_dists) if all_gt_dists else None

        if bad_count == 0:
            verdict = 'ok'
        elif bad_count == n_links:
            verdict = 'all_links_bad'
        else:
            verdict = 'some_links_bad'

        summary_rows.append({
            'source_label': source_label,
            'file': source_file,
            'id': complex_id,
            'chunk': chunk_idx,
            'sample': b,
            'n_generated': int(generate_mask[b].sum().item()),
            'n_links': n_links,
            'CA_CA_min': min(all_dists),
            'CA_CA_max': max(all_dists),
            'CA_CA_mean': sum(all_dists) / n_links,
            'CA_CA_rms_dev': rms_dev,
            'bad_CA_CA_count': bad_count,
            'GT_CA_CA_mean': gt_mean,
            'verdict': verdict,
        })

    return link_rows, summary_rows


def aggregate_structure_summary(
    sample_summaries: Sequence[dict],
    link_rows: Sequence[dict],
    *,
    ca_ca_tol: float,
) -> dict:
    if not sample_summaries:
        raise ValueError('No sample summaries to aggregate.')

    ref = sample_summaries[0]
    active = [s for s in sample_summaries if s['n_links']]
    n_samples = len(sample_summaries)

    if not active:
        return {
            'source_label': ref['source_label'],
            'file': ref['file'],
            'id': ref['id'],
            'n_samples': n_samples,
            'n_links_total': 0,
            'CA_CA_min': None,
            'CA_CA_max': None,
            'CA_CA_mean': None,
            'CA_CA_rms_dev': None,
            'bad_CA_CA_count': 0,
            'GT_CA_CA_mean': None,
            'samples_ok': 0,
            'samples_some_bad': 0,
            'samples_all_bad': 0,
            'worst_CA_CA': None,
            'worst_CA_CA_abs_dev': None,
            'worst_sample': None,
            'worst_res_i': None,
            'worst_res_j': None,
            'verdict': 'no_peptide_links',
            'ideal_CA_CA': IDEAL_CA_CA,
            'ca_ca_tol': ca_ca_tol,
        }

    all_dists = [float(r['CA_CA']) for r in link_rows]
    all_devs = [abs(d - IDEAL_CA_CA) for d in all_dists]
    gt_vals = [float(r['GT_CA_CA']) for r in link_rows if r.get('GT_CA_CA') is not None]
    bad_count = sum(int(s['bad_CA_CA_count']) for s in active)
    n_links_total = sum(int(s['n_links']) for s in active)

    samples_ok = sum(1 for s in active if s['verdict'] == 'ok')
    samples_some_bad = sum(1 for s in active if s['verdict'] == 'some_links_bad')
    samples_all_bad = sum(1 for s in active if s['verdict'] == 'all_links_bad')

    if bad_count == 0:
        verdict = 'ok'
    elif samples_all_bad == len(active):
        verdict = 'all_samples_bad'
    else:
        verdict = 'some_bad'

    worst_link = max(link_rows, key=lambda r: r['CA_CA_abs_dev']) if link_rows else None

    return {
        'source_label': ref['source_label'],
        'file': ref['file'],
        'id': ref['id'],
        'n_samples': n_samples,
        'n_links_total': n_links_total,
        'CA_CA_min': min(all_dists),
        'CA_CA_max': max(all_dists),
        'CA_CA_mean': sum(all_dists) / len(all_dists),
        'CA_CA_rms_dev': (sum(d * d for d in all_devs) / len(all_devs)) ** 0.5,
        'bad_CA_CA_count': bad_count,
        'GT_CA_CA_mean': sum(gt_vals) / len(gt_vals) if gt_vals else None,
        'samples_ok': samples_ok,
        'samples_some_bad': samples_some_bad,
        'samples_all_bad': samples_all_bad,
        'worst_CA_CA': worst_link['CA_CA'] if worst_link else None,
        'worst_CA_CA_abs_dev': worst_link['CA_CA_abs_dev'] if worst_link else None,
        'worst_sample': worst_link['sample'] if worst_link else None,
        'worst_res_i': worst_link['res_i'] if worst_link else None,
        'worst_res_j': worst_link['res_j'] if worst_link else None,
        'verdict': verdict,
        'ideal_CA_CA': IDEAL_CA_CA,
        'ca_ca_tol': ca_ca_tol,
    }


def load_pt_chunks(path: Path) -> Tuple[str, List[dict]]:
    data = torch.load(path, map_location='cpu')
    if isinstance(data, list):
        return path.stem, data
    if isinstance(data, dict) and 'trans' in data:
        return path.stem, [data]
    raise ValueError(f'Unexpected .pt contents in {path}: expected list of samples or sample dict.')


def analyze_pt_file(
    path: Path,
    *,
    ca_ca_tol: float,
    source_label: str,
) -> Tuple[List[dict], List[dict], dict]:
    complex_id, chunks = load_pt_chunks(path)
    all_links: List[dict] = []
    sample_summaries: List[dict] = []

    for chunk_idx, sample in enumerate(chunks):
        links, summaries = analyze_sample_dict(
            sample,
            ca_ca_tol=ca_ca_tol,
            source_file=str(path),
            complex_id=complex_id,
            source_label=source_label,
            chunk_idx=chunk_idx,
        )
        all_links.extend(links)
        sample_summaries.extend(summaries)

    structure_summary = aggregate_structure_summary(
        sample_summaries,
        all_links,
        ca_ca_tol=ca_ca_tol,
    )
    return all_links, sample_summaries, structure_summary


def print_report(
    path: Path,
    structure_summary: dict,
    sample_summaries: Sequence[dict],
    link_rows: Sequence[dict],
    ca_ca_tol: float,
) -> None:
    lo = IDEAL_CA_CA - ca_ca_tol
    hi = IDEAL_CA_CA + ca_ca_tol
    print(f'\n=== {path.name} ===')
    print(f'Ideal CA–CA: {IDEAL_CA_CA:.2f} Å  acceptable range: [{lo:.2f}, {hi:.2f}] Å')
    print(
        f"  structure [{structure_summary['verdict']}]: "
        f"{structure_summary['bad_CA_CA_count']}/{structure_summary['n_links_total']} bad links, "
        f"CA–CA min/mean/max = "
        f"{structure_summary['CA_CA_min']:.3f} / {structure_summary['CA_CA_mean']:.3f} / "
        f"{structure_summary['CA_CA_max']:.3f} Å"
        if structure_summary['n_links_total'] else
        f"  structure [{structure_summary['verdict']}]: no peptide links"
    )

    for ss in sample_summaries:
        if ss['n_links'] == 0:
            print(f"  sample {ss['sample']}: no consecutive generated links")
            continue
        flag = 'BAD' if ss['bad_CA_CA_count'] else 'ok'
        gt_note = ''
        if ss['GT_CA_CA_mean'] is not None:
            gt_note = f", GT mean={ss['GT_CA_CA_mean']:.3f} Å"
        print(
            f"  sample {ss['sample']} [{flag}]: "
            f"CA–CA min/mean/max = {ss['CA_CA_min']:.3f} / {ss['CA_CA_mean']:.3f} / {ss['CA_CA_max']:.3f} Å, "
            f"RMS dev={ss['CA_CA_rms_dev']:.3f} Å, "
            f"bad={ss['bad_CA_CA_count']}/{ss['n_links']}"
            f"{gt_note}"
        )

    bad_links = [r for r in link_rows if r['CA_CA_bad']]
    if bad_links:
        print('  worst links:')
        bad_links_sorted = sorted(bad_links, key=lambda r: r['CA_CA_abs_dev'], reverse=True)
        for r in bad_links_sorted[:5]:
            gt = f", GT={r['GT_CA_CA']:.3f}" if r['GT_CA_CA'] is not None else ''
            print(
                f"    sample {r['sample']} res {r['res_i']}→{r['res_j']}: "
                f"{r['CA_CA']:.3f} Å (dev {r['CA_CA_abs_dev']:.3f}{gt})"
            )


def write_csv(rows: Sequence[dict], out_path: Path, fieldnames: Sequence[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def write_json(rows: Sequence[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        json.dump(list(rows), f, indent=2)
        f.write('\n')


def write_outputs(
    out_dir: Path,
    structure_summaries: Sequence[dict],
    sample_summaries: Sequence[dict],
    link_rows: Sequence[dict],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        structure_summaries,
        out_dir / SUMMARY_CSV,
        fieldnames=[
            'source_label', 'id', 'file', 'n_samples', 'n_links_total',
            'CA_CA_min', 'CA_CA_max', 'CA_CA_mean', 'CA_CA_rms_dev',
            'bad_CA_CA_count', 'GT_CA_CA_mean',
            'samples_ok', 'samples_some_bad', 'samples_all_bad',
            'worst_CA_CA', 'worst_CA_CA_abs_dev', 'worst_sample', 'worst_res_i', 'worst_res_j',
            'verdict', 'ideal_CA_CA', 'ca_ca_tol',
        ],
    )
    write_json(structure_summaries, out_dir / SUMMARY_JSON)

    write_csv(
        sample_summaries,
        out_dir / SAMPLES_CSV,
        fieldnames=[
            'source_label', 'id', 'file', 'chunk', 'sample', 'n_generated', 'n_links',
            'CA_CA_min', 'CA_CA_max', 'CA_CA_mean', 'CA_CA_rms_dev',
            'bad_CA_CA_count', 'GT_CA_CA_mean', 'verdict',
        ],
    )

    write_csv(
        link_rows,
        out_dir / LINKS_CSV,
        fieldnames=[
            'source_label', 'id', 'file', 'chunk', 'sample', 'res_i', 'res_j',
            'CA_CA', 'CA_CA_abs_dev', 'CA_CA_bad', 'GT_CA_CA', 'GT_CA_CA_abs_dev',
        ],
    )


def main() -> int:
    args = _parse_args()
    sources = resolve_pt_sources(args.path, args.subdir)
    out_dir = output_directory(args.path, args.output_dir)

    all_links: List[dict] = []
    all_sample_summaries: List[dict] = []
    all_structure_summaries: List[dict] = []
    exit_code = 0

    for sample_dir, label in sources:
        pt_files = sorted(sample_dir.glob('*.pt'))
        if not pt_files:
            continue
        if not args.quiet:
            print(f'\nChecking {len(pt_files)} .pt file(s) in {sample_dir} ({label})')
        for pt_path in pt_files:
            links, sample_summaries, structure_summary = analyze_pt_file(
                pt_path,
                ca_ca_tol=args.ca_ca_tol,
                source_label=label,
            )
            all_links.extend(links)
            all_sample_summaries.extend(sample_summaries)
            all_structure_summaries.append(structure_summary)
            if not args.quiet:
                print_report(pt_path, structure_summary, sample_summaries, links, args.ca_ca_tol)
            if structure_summary.get('bad_CA_CA_count', 0):
                exit_code = 1

    write_outputs(out_dir, all_structure_summaries, all_sample_summaries, all_links)

    n_bad_structures = sum(
        1 for s in all_structure_summaries
        if s.get('n_links_total', 0) and s.get('bad_CA_CA_count', 0)
    )
    n_structures = sum(1 for s in all_structure_summaries if s.get('n_links_total', 0))
    print(f'\nWrote results to {out_dir}/')
    print(f'  {SUMMARY_CSV}  ({len(all_structure_summaries)} structures)')
    print(f'  {SAMPLES_CSV}  ({len(all_sample_summaries)} samples)')
    print(f'  {LINKS_CSV}     ({len(all_links)} links)')
    print(f'  {SUMMARY_JSON}')
    print(f'Done: {n_bad_structures}/{n_structures} structure(s) with bad raw CA–CA links.')
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
