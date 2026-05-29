import sys
sys.path.append('../')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import functools
import os
import argparse
import pandas as pd
from copy import deepcopy

from models_con.pep_dataloader import PepDataset
from pepbridge.utils.misc import load_config
from pepbridge.utils.train import recursive_to
from pepbridge.modules.common.geometry import reconstruct_backbone, reconstruct_backbone_partially, align, batch_align
from pepbridge.modules.protein.writers import save_pdb
from pepbridge.utils.data import PaddingCollate
from models_con.utils import process_dic
from pepbridge.utils.misc import seed_all
from models_con.torsion import full_atom_reconstruction, get_heavyatom_mask
from models_con.diffusion_model import DiffusionModel
collate_fn = PaddingCollate(eight=False)
from math import ceil
from datetime import datetime


# Repo root is the directory holding this file; data/output dirs are user-supplied.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('PEPBRIDGE_DATA', os.path.join(BASE_DIR, 'data'))
DEFAULT_CKPT = os.path.join(BASE_DIR, 'pepbridge_data', 'train_model1.pt')


def _parse_bool(s):
    if isinstance(s, bool):
        return s
    if s.lower() in {'1', 'true', 'yes', 'y', 't'}:
        return True
    if s.lower() in {'0', 'false', 'no', 'n', 'f'}:
        return False
    raise argparse.ArgumentTypeError(f'Expected a boolean string, got {s!r}')


def _build_parser():
    p = argparse.ArgumentParser(description='PepBridge inference (val set, multi-seed).')
    p.add_argument('--config', type=str, default=os.path.join(BASE_DIR, 'configs', 'learn_surf_angle.yaml'))
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--ckpt', type=str, default=DEFAULT_CKPT,
                   help=f'Checkpoint .pt (default: {DEFAULT_CKPT}).')
    p.add_argument('--tag', type=str, default='surf_on',
                   help='Run label used in the output directory name.')
    p.add_argument('--output', type=str, default=os.path.join(BASE_DIR, 'outputs'))
    p.add_argument('--num_steps', type=int, default=1000)
    p.add_argument('--num_samples', type=int, default=4)
    p.add_argument('--mini_batch_size', type=int, default=10)
    p.add_argument("--viol_guidance", type=_parse_bool, default=True)
    p.add_argument("--viol_start", type=float, default=0.5)
    p.add_argument("--viol_scale", type=float, default=0.05)
    p.add_argument("--w_bond", type=float, default=1.0,
                   help="Weight for C-N peptide bond length violation energy.")
    p.add_argument("--w_ca", type=float, default=0.2,
                   help="Weight for CA-CA spacing violation energy.")
    p.add_argument("--w_clash", type=float, default=0.02,
                   help="Weight for non-adjacent heavy-atom clash energy.")
    p.add_argument("--d_cn", type=float, default=1.33,
                   help="Target C_i -- N_{i+1} bond length (Angstrom).")
    p.add_argument("--d_caca", type=float, default=3.80,
                   help="Target CA_i -- CA_{i+1} distance (Angstrom).")
    p.add_argument("--d_clash", type=float, default=2.0,
                   help="Minimum allowed non-adjacent heavy-atom distance (Angstrom).")
    for name, label in [
        ('sample_surf', 'surface bridge diffusion'),
        ('sample_bb', 'backbone (trans + rot)'),
        ('sample_ang', 'torsion angles'),
        ('sample_seq', 'sequence'),
    ]:
        p.add_argument(
            f'--{name}',
            type=_parse_bool,
            nargs='?',
            const=True,
            default=True,
            help=f'Enable {label} (default: on). Pass false to disable.',
        )
    return p


if __name__ == '__main__':

    parser = _build_parser().parse_args()

    # seed
    config, cfg_name = load_config(parser.config)
    device = parser.device
    dataset = PepDataset(structure_dir = config.dataset.val.structure_dir, dataset_dir = config.dataset.val.dataset_dir,
                                name = config.dataset.val.name, transform=None, reset=config.dataset.val.reset)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=PaddingCollate(eight=False), 
                                    num_workers=4, pin_memory=True)
    ckpt = torch.load(parser.ckpt, map_location=device)

    process_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    seeds_list = ['123123', '456456', '789789', '101112', '613141']
    for seed in seeds_list:
        seed_all(int(seed))
        model = DiffusionModel(config.model, device).to(device)
        model.load_state_dict(process_dic(ckpt['model']))
        model.eval()

        ckpt_dir_parts = [p for p in os.path.dirname(os.path.normpath(parser.ckpt)).split(os.sep) if p]
        if len(ckpt_dir_parts) >= 2:
            save_name = ckpt_dir_parts[-2]
        elif ckpt_dir_parts:
            save_name = ckpt_dir_parts[-1]
        else:
            save_name = os.path.splitext(os.path.basename(parser.ckpt))[0]
        save_name = f'{process_time}_{save_name}_{parser.tag}'
        save_dir = f'{parser.output}/{save_name}/{seed}'
        os.makedirs(save_dir, exist_ok=True)
        print(f'Output directory: {parser.ckpt}')
        print(f'Steps: {parser.num_steps}')

        dic = {
        'id': [],
        'len': [],
        'tran': [],
        'aar': [],
        'rot': [],
        'trans_score_loss': [],
        'trans_x0_loss': [],
        'rot_score_loss': [],
        'rot_loss_x0': [],
        'bb_atom_loss': [],
        'seqs_loss': [],
        'angle_loss': [],
        'torsion_loss': [],
        'surface_loss': []
        }
        
        for i in tqdm(range(len(dataset))):
            
            item = dataset[i]
            num_samples = parser.num_samples
            data_list = [deepcopy(item) for _ in range(num_samples)]
            num_batches = ceil(num_samples / parser.mini_batch_size)
            
            total_ca_dist, total_rot_dist, total_aar = 0, 0, 0
            total_trans_score_loss, total_trans_x0_loss = 0, 0
            total_rot_score_loss, total_rot_loss_x0 = 0, 0
            total_bb_atom_loss, total_seqs_loss = 0, 0
            total_angle_loss, total_torsion_loss = 0, 0
            total_surface_loss = 0

            total_len = 0  
            sample_count = 0
            
            results_by_id = {}
            for j in range(num_batches):
                start = j * parser.mini_batch_size
                end = min((j + 1) * parser.mini_batch_size, num_samples)
                mini_batch_data = data_list[start:end]
            
                batch = recursive_to(collate_fn(mini_batch_data), device)
            
                with torch.no_grad():
                    loss, loss_dict = model(batch)
                    traj_1 = model.sample(
                        batch,
                        num_steps=parser.num_steps,
                        sample_surf=parser.sample_surf,
                        sample_bb=parser.sample_bb,
                        sample_ang=parser.sample_ang,
                        sample_seq=parser.sample_seq,
                        viol_guidance=parser.viol_guidance,
                        viol_start=parser.viol_start,
                        viol_scale=parser.viol_scale,
                        w_bond=parser.w_bond,
                        w_ca=parser.w_ca,
                        w_clash=parser.w_clash,
                        d_cn=parser.d_cn,
                        d_caca=parser.d_caca,
                        d_clash=parser.d_clash,
                    )

                    mask = batch['generate_mask']
                    mask_sum = mask.sum().cpu().item()
                    total_len += mask_sum
                    sample_count += 1

                    ca_dist = torch.sqrt(torch.sum((traj_1[-1]['trans'] - traj_1[-1]['trans_1'])**2 * mask[..., None].cpu().long()) / (mask_sum + 1e-8))
                    rot_dist = torch.sqrt(torch.sum((traj_1[-1]['rotmats'] - traj_1[-1]['rotmats_1'])**2 * mask[..., None, None].cpu().long()) / (mask_sum + 1e-8))
                    aar = torch.sum((traj_1[-1]['seqs'] == traj_1[-1]['seqs_1']) * mask.long().cpu()) / (mask_sum + 1e-8)

                    total_ca_dist += ca_dist.item()
                    total_rot_dist += rot_dist.item()
                    total_aar += aar.item()
                    total_trans_score_loss += loss_dict['trans_score_loss'].item()
                    total_trans_x0_loss += loss_dict['trans_x0_loss'].item()
                    total_rot_score_loss += loss_dict['rot_score_loss'].item()
                    total_rot_loss_x0 += loss_dict['rot_loss_x0'].item()
                    total_bb_atom_loss += loss_dict['bb_atom_loss'].item()
                    total_seqs_loss += loss_dict['seqs_loss'].item()
                    total_angle_loss += loss_dict['angle_loss'].item()
                    total_torsion_loss += loss_dict['torsion_loss'].item()
                    total_surface_loss += loss_dict['surface_loss'].item()

                    traj_1[-1]['batch'] = batch
            
                    item_id = item['id']
                    
                    if item_id not in results_by_id:
                        results_by_id[item_id] = []
                    results_by_id[item_id].append(traj_1[-1])

            item_id = item['id'] 
            torch.save(results_by_id[item_id], f'{save_dir}/{item_id}.pt')
            
            avg_ca_dist = total_ca_dist / num_batches
            avg_rot_dist = total_rot_dist / num_batches
            avg_aar = total_aar / num_batches
            avg_trans_score_loss = total_trans_score_loss / num_batches
            avg_trans_x0_loss = total_trans_x0_loss / num_batches
            avg_rot_score_loss = total_rot_score_loss / num_batches
            avg_rot_loss_x0 = total_rot_loss_x0 / num_batches
            avg_bb_atom_loss = total_bb_atom_loss / num_batches
            avg_seqs_loss = total_seqs_loss / num_batches
            avg_angle_loss = total_angle_loss / num_batches
            avg_torsion_loss = total_torsion_loss / num_batches
            avg_surface_loss = total_surface_loss / num_batches

            print(f"[Summary] tran: {avg_ca_dist:.4f}, "
                    f"rot: {avg_rot_dist:.4f}, "
                    f"aar: {avg_aar:.4f}, "
                    f"len: {total_len}, "
                    f"trans_score_loss: {avg_trans_score_loss:.6f}, "
                    f"trans_x0_loss: {avg_trans_x0_loss:.6f}, "
                    f"rot_score_loss: {avg_rot_score_loss:.6f}, "
                    f"rot_loss_x0: {avg_rot_loss_x0:.6f}, "
                    f"bb_atom_loss: {avg_bb_atom_loss:.6f}, "
                    f"seqs_loss: {avg_seqs_loss:.6f}, "
                    f"angle_loss: {avg_angle_loss:.6f}, "
                    f"torsion_loss: {avg_torsion_loss:.6f}, "
                    f"surface_loss: {avg_surface_loss:.6f}"
                )

            dic['tran'].append(avg_ca_dist)
            dic['rot'].append(avg_rot_dist)
            dic['aar'].append(avg_aar)
            dic['trans_score_loss'].append(avg_trans_score_loss)
            dic['trans_x0_loss'].append(avg_trans_x0_loss)
            dic['rot_score_loss'].append(avg_rot_score_loss)
            dic['rot_loss_x0'].append(avg_rot_loss_x0)
            dic['bb_atom_loss'].append(avg_bb_atom_loss)
            dic['seqs_loss'].append(avg_seqs_loss)
            dic['angle_loss'].append(avg_angle_loss)
            dic['torsion_loss'].append(avg_torsion_loss)
            dic['surface_loss'].append(avg_surface_loss)
            dic['id'].append(item['id'])  
            dic['len'].append(total_len)

            del traj_1, batch, loss_dict
            # torch.cuda.empty_cache()
            # gc.collect()

        # Save results
        dic = pd.DataFrame(dic)
        dic.to_csv(f'{parser.output}/{save_name}_{seed}.csv', index=None)