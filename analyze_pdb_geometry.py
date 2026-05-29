#!/usr/bin/env python3
"""
analyze_pdb_geometry.py

Analyze peptide geometry violations in receptor-peptide PDB folders.

Assumptions:
  - Receptor chain is chain A by default.
  - Generated/ground-truth peptide chain is the last chain in alphabetical order
    (e.g. A/B/C/D → D) unless --peptide-chain is set.
  - Each input folder contains multiple .pdb files.
  - Each input folder should contain gt.pdb, used as the ground truth reference.

Outputs:
  summary.csv              one row per PDB
  peptide_links.csv        per consecutive peptide-residue link: C-N, CA-CA, angles, omega
  local_geometry.csv       per residue: N-CA, CA-C, C-O, N-CA-C
  clashes.csv              top severe intra-peptide and receptor-peptide clashes
  comparison_to_gt.csv     generated PDB metrics compared to gt.pdb within the same folder
  report.md                compact human-readable report

No external Python dependencies are required.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# ----------------------------
# Reference geometry constants
# ----------------------------

IDEAL = {
    "N_CA": 1.458,
    "CA_C": 1.525,
    "C_O": 1.231,
    "C_N_NEXT": 1.329,
    "CA_CA_NEXT": 3.80,
    "N_CA_C": 111.2,
    "CA_C_N_NEXT": 116.2,
    "C_N_CA_NEXT": 121.7,
}

DEFAULT_TOL = {
    # intentionally permissive; useful for generated structures
    "N_CA": 0.06,
    "CA_C": 0.06,
    "C_O": 0.06,
    "C_N_NEXT": 0.20,
    "CA_CA_NEXT": 0.50,
    "N_CA_C": 12.0,
    "CA_C_N_NEXT": 20.0,
    "C_N_CA_NEXT": 20.0,
    # trans peptide bond should be near +/-180; proline cis can be real, so this is a warning
    "OMEGA_TRANS_ABS_ERR": 30.0,
}

VDW_RADII = {
    "H": 1.10,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
}


# ----------------------------
# Basic geometry
# ----------------------------

@dataclass(frozen=True)
class Atom:
    serial: int
    name: str
    resname: str
    chain: str
    resseq: int
    icode: str
    x: float
    y: float
    z: float
    element: str

    @property
    def res_id(self) -> Tuple[str, int, str, str]:
        return (self.chain, self.resseq, self.icode, self.resname)

    @property
    def atom_label(self) -> str:
        ins = self.icode if self.icode else ""
        return f"{self.chain}:{self.resname}{self.resseq}{ins}:{self.name}"


def vec(a: Atom) -> Tuple[float, float, float]:
    return (a.x, a.y, a.z)


def sub(u: Sequence[float], v: Sequence[float]) -> Tuple[float, float, float]:
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u: Sequence[float], v: Sequence[float]) -> Tuple[float, float, float]:
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def norm(u: Sequence[float]) -> float:
    return math.sqrt(dot(u, u))


def scale(u: Sequence[float], s: float) -> Tuple[float, float, float]:
    return (u[0] * s, u[1] * s, u[2] * s)


def distance(a: Atom, b: Atom) -> float:
    return norm(sub(vec(a), vec(b)))


def angle_deg(a: Atom, b: Atom, c: Atom) -> float:
    """Angle ABC in degrees."""
    v1 = sub(vec(a), vec(b))
    v2 = sub(vec(c), vec(b))
    denom = norm(v1) * norm(v2)
    if denom == 0:
        return float("nan")
    cosang = max(-1.0, min(1.0, dot(v1, v2) / denom))
    return math.degrees(math.acos(cosang))


def dihedral_deg(a: Atom, b: Atom, c: Atom, d: Atom) -> float:
    """Dihedral angle A-B-C-D in degrees."""
    p0, p1, p2, p3 = vec(a), vec(b), vec(c), vec(d)
    b0 = sub(p0, p1)
    b1 = sub(p2, p1)
    b2 = sub(p3, p2)

    b1_norm = norm(b1)
    if b1_norm == 0:
        return float("nan")
    b1u = scale(b1, 1.0 / b1_norm)

    v = sub(b0, scale(b1u, dot(b0, b1u)))
    w = sub(b2, scale(b1u, dot(b2, b1u)))

    nv = norm(v)
    nw = norm(w)
    if nv == 0 or nw == 0:
        return float("nan")

    x = dot(v, w)
    y = dot(cross(b1u, v), w)
    return math.degrees(math.atan2(y, x))


def abs_trans_omega_error(omega: float) -> float:
    """Absolute distance of omega from trans +/-180 deg."""
    if math.isnan(omega):
        return float("nan")
    return abs(180.0 - abs(omega))


def safe_ratio(value: Optional[float], ref: Optional[float]) -> Optional[float]:
    if value is None or ref is None or ref == 0:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(ref, float) and math.isnan(ref):
        return None
    return value / ref


def pct_error(value: Optional[float], ref: Optional[float]) -> Optional[float]:
    r = safe_ratio(value, ref)
    if r is None:
        return None
    return 100.0 * (r - 1.0)


# ----------------------------
# PDB parsing
# ----------------------------

def parse_pdb(path: Path, keep_altloc: Tuple[str, ...] = ("", "A")) -> List[Atom]:
    atoms: List[Atom] = []
    with path.open("r", errors="replace") as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue

            altloc = line[16].strip()
            if altloc not in keep_altloc:
                continue

            try:
                serial = int(line[6:11])
                name = line[12:16].strip()
                resname = line[17:20].strip()
                chain = line[21].strip()
                resseq = int(line[22:26])
                icode = line[26].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                element = line[76:78].strip().upper()
                if not element:
                    # fallback from atom name
                    element = "".join(ch for ch in name if ch.isalpha())[:1].upper()
            except Exception:
                continue

            atoms.append(
                Atom(
                    serial=serial,
                    name=name,
                    resname=resname,
                    chain=chain,
                    resseq=resseq,
                    icode=icode,
                    x=x,
                    y=y,
                    z=z,
                    element=element,
                )
            )
    return atoms


def unique_chains(atoms: Sequence[Atom]) -> List[str]:
    """Return unique chain IDs in alphabetical order."""
    return sorted({a.chain for a in atoms if a.chain})


def resolve_peptide_chain(atoms: Sequence[Atom], peptide_chain: Optional[str]) -> str:
    """Use explicit chain ID, or the last chain in alphabetical order."""
    chains = unique_chains(atoms)
    if not chains:
        raise ValueError("No chains found in PDB.")
    if peptide_chain is not None:
        if peptide_chain not in chains:
            raise ValueError(
                f"Peptide chain {peptide_chain!r} not found; chains present: {chains}"
            )
        return peptide_chain
    return chains[-1]


def residues_by_chain(atoms: Sequence[Atom], chain: str) -> List[Tuple[Tuple[str, int, str, str], Dict[str, Atom]]]:
    """Return residues in file order, each as (res_id, atom_name -> Atom)."""
    result: List[Tuple[Tuple[str, int, str, str], Dict[str, Atom]]] = []
    seen: Dict[Tuple[str, int, str, str], Dict[str, Atom]] = {}
    for atom in atoms:
        if atom.chain != chain:
            continue
        rid = atom.res_id
        if rid not in seen:
            seen[rid] = {}
            result.append((rid, seen[rid]))
        # keep the first atom with this name
        seen[rid].setdefault(atom.name, atom)
    return result


def required_backbone_atoms(res_atoms: Dict[str, Atom]) -> bool:
    return all(name in res_atoms for name in ("N", "CA", "C", "O"))


# ----------------------------
# Geometry analysis
# ----------------------------

def analyze_local_geometry(
    folder: Path,
    pdb_path: Path,
    peptide_residues: List[Tuple[Tuple[str, int, str, str], Dict[str, Atom]]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for idx, (rid, ra) in enumerate(peptide_residues, start=1):
        chain, resseq, icode, resname = rid
        row: Dict[str, object] = {
            "folder": str(folder),
            "pdb": pdb_path.name,
            "peptide_index": idx,
            "chain": chain,
            "resname": resname,
            "resseq": resseq,
            "icode": icode,
            "res_label": f"{resname}{resseq}{icode}",
        }

        if required_backbone_atoms(ra):
            N, CA, C, O = ra["N"], ra["CA"], ra["C"], ra["O"]
            vals = {
                "N_CA": distance(N, CA),
                "CA_C": distance(CA, C),
                "C_O": distance(C, O),
                "N_CA_C": angle_deg(N, CA, C),
            }
            for key, val in vals.items():
                row[key] = val
                row[f"{key}_ideal"] = IDEAL[key]
                row[f"{key}_ratio"] = safe_ratio(val, IDEAL[key])
                row[f"{key}_pct_error"] = pct_error(val, IDEAL[key])
                row[f"{key}_abs_dev"] = abs(val - IDEAL[key])
                row[f"{key}_bad"] = abs(val - IDEAL[key]) > DEFAULT_TOL[key]
        else:
            row["missing_backbone"] = True

        rows.append(row)
    return rows


def analyze_peptide_links(
    folder: Path,
    pdb_path: Path,
    peptide_residues: List[Tuple[Tuple[str, int, str, str], Dict[str, Atom]]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    for i in range(len(peptide_residues) - 1):
        rid1, r1 = peptide_residues[i]
        rid2, r2 = peptide_residues[i + 1]
        chain1, resseq1, icode1, resname1 = rid1
        chain2, resseq2, icode2, resname2 = rid2

        row: Dict[str, object] = {
            "folder": str(folder),
            "pdb": pdb_path.name,
            "link_index": i + 1,
            "from_res": f"{resname1}{resseq1}{icode1}",
            "to_res": f"{resname2}{resseq2}{icode2}",
            "link_label": f"{resname1}{resseq1}{icode1}-{resname2}{resseq2}{icode2}",
        }

        if required_backbone_atoms(r1) and required_backbone_atoms(r2):
            N1, CA1, C1 = r1["N"], r1["CA"], r1["C"]
            N2, CA2, C2 = r2["N"], r2["CA"], r2["C"]

            vals = {
                "C_N_NEXT": distance(C1, N2),
                "CA_CA_NEXT": distance(CA1, CA2),
                "CA_C_N_NEXT": angle_deg(CA1, C1, N2),
                "C_N_CA_NEXT": angle_deg(C1, N2, CA2),
            }
            for key, val in vals.items():
                row[key] = val
                row[f"{key}_ideal"] = IDEAL[key]
                row[f"{key}_ratio"] = safe_ratio(val, IDEAL[key])
                row[f"{key}_pct_error"] = pct_error(val, IDEAL[key])
                row[f"{key}_abs_dev"] = abs(val - IDEAL[key])
                row[f"{key}_bad"] = abs(val - IDEAL[key]) > DEFAULT_TOL[key]

            omega = dihedral_deg(CA1, C1, N2, CA2)
            row["omega_CA_C_N_CA"] = omega
            row["omega_trans_abs_error"] = abs_trans_omega_error(omega)
            row["omega_trans_bad"] = row["omega_trans_abs_error"] > DEFAULT_TOL["OMEGA_TRANS_ABS_ERR"]

            # Phi/Psi-like values are useful, but unreliable if peptide bond is broken.
            row["psi_N_CA_C_N_NEXT"] = dihedral_deg(N1, CA1, C1, N2)
            row["phi_C_N_CA_C_NEXT"] = dihedral_deg(C1, N2, CA2, C2)
        else:
            row["missing_backbone"] = True

        rows.append(row)

    return rows


def is_hydrogen(atom: Atom) -> bool:
    return atom.element.upper() == "H" or atom.name.upper().startswith("H")


def vdw_radius(atom: Atom) -> float:
    return VDW_RADII.get(atom.element.upper(), 1.70)


def is_peptide_c_n_bond(a: Atom, b: Atom) -> bool:
    if a.chain != b.chain:
        return False
    if abs(a.resseq - b.resseq) != 1:
        return False
    names = {a.name, b.name}
    return names == {"C", "N"}


def analyze_clashes(
    folder: Path,
    pdb_path: Path,
    atoms: Sequence[Atom],
    peptide_chain: str,
    receptor_chain: str,
    top_n: int,
    clash_distance_cutoff: float,
    vdw_overlap_cutoff: float,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    pep_atoms = [a for a in atoms if a.chain == peptide_chain and not is_hydrogen(a)]
    rec_atoms = [a for a in atoms if a.chain == receptor_chain and not is_hydrogen(a)]

    all_clashes: List[Dict[str, object]] = []
    counters = {
        "intra_peptide_pairs_lt_1_0": 0,
        "intra_peptide_pairs_lt_1_5": 0,
        "intra_peptide_pairs_lt_2_0": 0,
        "intra_peptide_vdw_clashes": 0,
        "inter_chain_pairs_lt_1_0": 0,
        "inter_chain_pairs_lt_1_5": 0,
        "inter_chain_pairs_lt_2_0": 0,
        "inter_chain_vdw_clashes": 0,
        "min_intra_peptide_distance": None,
        "min_inter_chain_distance": None,
    }

    def add_pair(a: Atom, b: Atom, clash_type: str, seq_sep: Optional[int]) -> None:
        d = distance(a, b)
        overlap = vdw_radius(a) + vdw_radius(b) - d
        is_vdw_clash = overlap > vdw_overlap_cutoff
        if d <= clash_distance_cutoff or is_vdw_clash:
            all_clashes.append(
                {
                    "folder": str(folder),
                    "pdb": pdb_path.name,
                    "clash_type": clash_type,
                    "atom1": a.atom_label,
                    "atom2": b.atom_label,
                    "residue_separation": seq_sep,
                    "distance": d,
                    "vdw_overlap": overlap,
                    "distance_lt_1_0": d < 1.0,
                    "distance_lt_1_5": d < 1.5,
                    "distance_lt_2_0": d < 2.0,
                    "vdw_clash": is_vdw_clash,
                }
            )

    # Intra-peptide, inter-residue only.
    for i in range(len(pep_atoms)):
        for j in range(i + 1, len(pep_atoms)):
            a, b = pep_atoms[i], pep_atoms[j]
            if a.res_id == b.res_id:
                continue
            if is_peptide_c_n_bond(a, b):
                continue

            d = distance(a, b)
            counters["min_intra_peptide_distance"] = (
                d if counters["min_intra_peptide_distance"] is None else min(counters["min_intra_peptide_distance"], d)
            )
            if d < 1.0:
                counters["intra_peptide_pairs_lt_1_0"] += 1
            if d < 1.5:
                counters["intra_peptide_pairs_lt_1_5"] += 1
            if d < 2.0:
                counters["intra_peptide_pairs_lt_2_0"] += 1
            if vdw_radius(a) + vdw_radius(b) - d > vdw_overlap_cutoff:
                counters["intra_peptide_vdw_clashes"] += 1
            add_pair(a, b, "intra_peptide", abs(a.resseq - b.resseq))

    # Receptor-peptide.
    for a in rec_atoms:
        for b in pep_atoms:
            d = distance(a, b)
            counters["min_inter_chain_distance"] = (
                d if counters["min_inter_chain_distance"] is None else min(counters["min_inter_chain_distance"], d)
            )
            if d < 1.0:
                counters["inter_chain_pairs_lt_1_0"] += 1
            if d < 1.5:
                counters["inter_chain_pairs_lt_1_5"] += 1
            if d < 2.0:
                counters["inter_chain_pairs_lt_2_0"] += 1
            if vdw_radius(a) + vdw_radius(b) - d > vdw_overlap_cutoff:
                counters["inter_chain_vdw_clashes"] += 1
            add_pair(a, b, "receptor_peptide", None)

    all_clashes.sort(key=lambda r: (float(r["distance"]), -float(r["vdw_overlap"])))
    return all_clashes[:top_n], counters


def mean_abs(values: Iterable[float]) -> Optional[float]:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return None
    return sum(abs(v) for v in vals) / len(vals)


def rms(values: Iterable[float]) -> Optional[float]:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return None
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def count_true(rows: Sequence[Dict[str, object]], key: str) -> int:
    return sum(1 for r in rows if bool(r.get(key, False)))


def analyze_one_pdb(
    folder: Path,
    pdb_path: Path,
    peptide_chain: Optional[str],
    receptor_chain: str,
    top_clashes: int,
    clash_distance_cutoff: float,
    vdw_overlap_cutoff: float,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    atoms = parse_pdb(pdb_path)
    peptide_chain = resolve_peptide_chain(atoms, peptide_chain)
    pep_res = residues_by_chain(atoms, peptide_chain)
    rec_res = residues_by_chain(atoms, receptor_chain)

    local_rows = analyze_local_geometry(folder, pdb_path, pep_res)
    link_rows = analyze_peptide_links(folder, pdb_path, pep_res)
    clash_rows, clash_counts = analyze_clashes(
        folder=folder,
        pdb_path=pdb_path,
        atoms=atoms,
        peptide_chain=peptide_chain,
        receptor_chain=receptor_chain,
        top_n=top_clashes,
        clash_distance_cutoff=clash_distance_cutoff,
        vdw_overlap_cutoff=vdw_overlap_cutoff,
    )

    c_n_devs = [float(r.get("C_N_NEXT_abs_dev", float("nan"))) for r in link_rows]
    ca_ca_devs = [float(r.get("CA_CA_NEXT_abs_dev", float("nan"))) for r in link_rows]
    angle_devs = []
    for r in link_rows:
        for key in ("CA_C_N_NEXT_abs_dev", "C_N_CA_NEXT_abs_dev"):
            if key in r:
                angle_devs.append(float(r[key]))

    local_bond_devs = []
    for r in local_rows:
        for key in ("N_CA_abs_dev", "CA_C_abs_dev", "C_O_abs_dev"):
            if key in r:
                local_bond_devs.append(float(r[key]))

    n_links = max(0, len(pep_res) - 1)

    summary: Dict[str, object] = {
        "folder": str(folder),
        "pdb": pdb_path.name,
        "peptide_chain": peptide_chain,
        "receptor_chain": receptor_chain,
        "is_gt": pdb_path.name.lower() == "gt.pdb",
        "n_atoms_total": len(atoms),
        "n_receptor_residues": len(rec_res),
        "n_peptide_residues": len(pep_res),
        "n_peptide_links": n_links,
        "missing_peptide_backbone_residues": sum(1 for _, ra in pep_res if not required_backbone_atoms(ra)),
        "local_backbone_bond_abs_dev_mean": mean_abs(local_bond_devs),
        "C_N_NEXT_abs_dev_mean": mean_abs(c_n_devs),
        "C_N_NEXT_abs_dev_rms": rms(c_n_devs),
        "CA_CA_NEXT_abs_dev_mean": mean_abs(ca_ca_devs),
        "CA_CA_NEXT_abs_dev_rms": rms(ca_ca_devs),
        "peptide_angle_abs_dev_mean": mean_abs(angle_devs),
        "bad_C_N_NEXT_count": count_true(link_rows, "C_N_NEXT_bad"),
        "bad_CA_CA_NEXT_count": count_true(link_rows, "CA_CA_NEXT_bad"),
        "bad_CA_C_N_NEXT_count": count_true(link_rows, "CA_C_N_NEXT_bad"),
        "bad_C_N_CA_NEXT_count": count_true(link_rows, "C_N_CA_NEXT_bad"),
        "bad_omega_trans_count": count_true(link_rows, "omega_trans_bad"),
        "bad_local_N_CA_count": count_true(local_rows, "N_CA_bad"),
        "bad_local_CA_C_count": count_true(local_rows, "CA_C_bad"),
        "bad_local_C_O_count": count_true(local_rows, "C_O_bad"),
        "bad_local_N_CA_C_count": count_true(local_rows, "N_CA_C_bad"),
    }
    summary.update(clash_counts)

    # Fractions are easier to compare across peptide lengths.
    denom_links = n_links if n_links else None
    for count_col in (
        "bad_C_N_NEXT_count",
        "bad_CA_CA_NEXT_count",
        "bad_CA_C_N_NEXT_count",
        "bad_C_N_CA_NEXT_count",
        "bad_omega_trans_count",
    ):
        summary[count_col.replace("_count", "_frac")] = safe_ratio(float(summary[count_col]), float(denom_links)) if denom_links else None

    # Simple ranking score. It is not a physical energy; just a quick sanity-ranking metric.
    summary["violation_score"] = (
        float(summary.get("bad_C_N_NEXT_count") or 0) * 5.0
        + float(summary.get("bad_CA_CA_NEXT_count") or 0) * 3.0
        + float(summary.get("bad_CA_C_N_NEXT_count") or 0) * 1.0
        + float(summary.get("bad_C_N_CA_NEXT_count") or 0) * 1.0
        + min(float(summary.get("intra_peptide_pairs_lt_1_5") or 0), 50.0) * 0.5
        + min(float(summary.get("inter_chain_pairs_lt_1_5") or 0), 50.0) * 0.2
    )

    return summary, link_rows, local_rows, clash_rows


# ----------------------------
# Output helpers
# ----------------------------

def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return

    # Preserve first-seen order across heterogeneous dictionaries.
    fields: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fmt(x: object, digits: int = 3) -> str:
    if x is None:
        return "NA"
    if isinstance(x, float):
        if math.isnan(x):
            return "NA"
        return f"{x:.{digits}f}"
    return str(x)


def make_comparison_to_gt(summary_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    metrics = [
        "violation_score",
        "C_N_NEXT_abs_dev_mean",
        "C_N_NEXT_abs_dev_rms",
        "CA_CA_NEXT_abs_dev_mean",
        "CA_CA_NEXT_abs_dev_rms",
        "peptide_angle_abs_dev_mean",
        "bad_C_N_NEXT_count",
        "bad_CA_CA_NEXT_count",
        "bad_omega_trans_count",
        "intra_peptide_pairs_lt_1_5",
        "intra_peptide_pairs_lt_2_0",
        "intra_peptide_vdw_clashes",
        "inter_chain_pairs_lt_1_5",
        "inter_chain_pairs_lt_2_0",
        "inter_chain_vdw_clashes",
    ]

    by_folder: Dict[str, List[Dict[str, object]]] = {}
    for row in summary_rows:
        by_folder.setdefault(str(row["folder"]), []).append(row)

    out: List[Dict[str, object]] = []
    for folder, rows in by_folder.items():
        gt = next((r for r in rows if str(r["pdb"]).lower() == "gt.pdb"), None)
        if gt is None:
            continue

        for row in rows:
            if str(row["pdb"]).lower() == "gt.pdb":
                continue
            for metric in metrics:
                gen_val = row.get(metric)
                gt_val = gt.get(metric)
                diff = None
                ratio = None
                if isinstance(gen_val, (int, float)) and isinstance(gt_val, (int, float)):
                    if not (isinstance(gen_val, float) and math.isnan(gen_val)) and not (isinstance(gt_val, float) and math.isnan(gt_val)):
                        diff = float(gen_val) - float(gt_val)
                        ratio = safe_ratio(float(gen_val), float(gt_val))

                out.append(
                    {
                        "folder": folder,
                        "pdb": row["pdb"],
                        "metric": metric,
                        "generated_value": gen_val,
                        "gt_value": gt_val,
                        "diff_generated_minus_gt": diff,
                        "ratio_generated_to_gt": ratio,
                    }
                )

    return out


def write_report(path: Path, summary_rows: Sequence[Dict[str, object]], comparison_rows: Sequence[Dict[str, object]]) -> None:
    by_folder: Dict[str, List[Dict[str, object]]] = {}
    for row in summary_rows:
        by_folder.setdefault(str(row["folder"]), []).append(row)

    lines: List[str] = []
    lines.append("# PDB peptide geometry report\n")
    lines.append("Assumptions: receptor chain A; peptide chain is the last chain alphabetically unless overridden.\n")
    lines.append("The `violation_score` is a heuristic ranking score, not a physical energy.\n")

    for folder, rows in sorted(by_folder.items()):
        lines.append(f"\n## {folder}\n")
        rows_sorted = sorted(rows, key=lambda r: float(r.get("violation_score") or 0), reverse=True)

        lines.append("| PDB | GT | residues | bad C-N | bad CA-CA | C-N RMS dev | CA-CA RMS dev | intra <1.5Å | intra <2.0Å | inter <2.0Å | score |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows_sorted:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(r["pdb"]),
                        str(r["is_gt"]),
                        fmt(r.get("n_peptide_residues"), 0),
                        fmt(r.get("bad_C_N_NEXT_count"), 0),
                        fmt(r.get("bad_CA_CA_NEXT_count"), 0),
                        fmt(r.get("C_N_NEXT_abs_dev_rms")),
                        fmt(r.get("CA_CA_NEXT_abs_dev_rms")),
                        fmt(r.get("intra_peptide_pairs_lt_1_5"), 0),
                        fmt(r.get("intra_peptide_pairs_lt_2_0"), 0),
                        fmt(r.get("inter_chain_pairs_lt_2_0"), 0),
                        fmt(r.get("violation_score")),
                    ]
                )
                + " |"
            )

        if not any(str(r["pdb"]).lower() == "gt.pdb" for r in rows):
            lines.append("\nWarning: no `gt.pdb` found in this folder, so comparison_to_gt.csv has no entries for it.\n")

    path.write_text("\n".join(lines))


# ----------------------------
# CLI
# ----------------------------

def collect_pdbs(input_folders: Sequence[Path]) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for folder in input_folders:
        if not folder.exists():
            print(f"[WARN] Missing folder: {folder}")
            continue
        if not folder.is_dir():
            print(f"[WARN] Not a folder: {folder}")
            continue

        pdbs = sorted(folder.glob("*.pdb"), key=lambda p: (p.name.lower() != "gt.pdb", p.name.lower()))
        if not pdbs:
            print(f"[WARN] No PDB files in: {folder}")
        for pdb in pdbs:
            pairs.append((folder, pdb))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze peptide geometry violations in folders of PDB files."
    )
    parser.add_argument(
        "folders",
        nargs="+",
        type=Path,
        help="One or more folders containing PDB files. Each folder should contain gt.pdb.",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("pdb_geometry_report"),
        help="Output directory. Default: pdb_geometry_report",
    )
    parser.add_argument("--receptor-chain", default="A", help="Receptor chain ID. Default: A")
    parser.add_argument(
        "--peptide-chain",
        default=None,
        help="Peptide chain ID. Default: last chain in alphabetical order per PDB (e.g. A/B/C/D → D).",
    )
    parser.add_argument("--top-clashes", type=int, default=100, help="Max clash rows saved per PDB. Default: 100")
    parser.add_argument("--clash-distance-cutoff", type=float, default=2.0, help="Save pairs below this distance. Default: 2.0 Å")
    parser.add_argument("--vdw-overlap-cutoff", type=float, default=0.4, help="VDW overlap threshold for clashes. Default: 0.4 Å")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []
    link_rows: List[Dict[str, object]] = []
    local_rows: List[Dict[str, object]] = []
    clash_rows: List[Dict[str, object]] = []

    pdb_pairs = collect_pdbs(args.folders)
    if not pdb_pairs:
        raise SystemExit("No PDB files found.")

    for folder, pdb_path in pdb_pairs:
        try:
            summary, links, locals_, clashes = analyze_one_pdb(
                folder=folder,
                pdb_path=pdb_path,
                peptide_chain=args.peptide_chain,
                receptor_chain=args.receptor_chain,
                top_clashes=args.top_clashes,
                clash_distance_cutoff=args.clash_distance_cutoff,
                vdw_overlap_cutoff=args.vdw_overlap_cutoff,
            )
            summary_rows.append(summary)
            link_rows.extend(links)
            local_rows.extend(locals_)
            clash_rows.extend(clashes)
            print(f"[OK] {pdb_path}")
        except Exception as e:
            print(f"[ERROR] {pdb_path}: {e}")
            summary_rows.append(
                {
                    "folder": str(folder),
                    "pdb": pdb_path.name,
                    "error": str(e),
                }
            )

    comparison_rows = make_comparison_to_gt(summary_rows)

    write_csv(args.out / "summary.csv", summary_rows)
    write_csv(args.out / "peptide_links.csv", link_rows)
    write_csv(args.out / "local_geometry.csv", local_rows)
    write_csv(args.out / "clashes.csv", clash_rows)
    write_csv(args.out / "comparison_to_gt.csv", comparison_rows)
    write_report(args.out / "report.md", summary_rows, comparison_rows)

    print("")
    print(f"Done. Results written to: {args.out}")
    print("Main files:")
    print(f"  {args.out / 'report.md'}")
    print(f"  {args.out / 'summary.csv'}")
    print(f"  {args.out / 'peptide_links.csv'}")
    print(f"  {args.out / 'clashes.csv'}")
    print(f"  {args.out / 'comparison_to_gt.csv'}")


if __name__ == "__main__":
    main()
