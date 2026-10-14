import os
import random
import logging
import datetime
import pandas as pd
import joblib
import pickle
import lmdb
import subprocess
import torch
from Bio import PDB, SeqRecord, SeqIO, Seq
from Bio.PDB import PDBExceptions
from Bio.PDB import Polypeptide
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from ..utils.protein import parsers, constants
from ._base import register_dataset


ALLOWED_AG_TYPES = {
    'protein',
    'protein | protein',
    'protein | protein | protein',
    'protein | protein | protein | protein | protein',
    'protein | protein | protein | protein',
}

RESOLUTION_THRESHOLD = 4.0

TEST_ANTIGENS = [
    'sars-cov-2 receptor binding domain',
    'hiv-1 envelope glycoprotein gp160',
    'mers s',
    'influenza a virus',
    'cd27 antigen',
]


def nan_to_empty_string(val):
    if val != val or not val:
        return ''
    else:
        return val


def nan_to_none(val):
    if val != val or not val:
        return None
    else:
        return val


def split_sabdab_delimited_str(val):
    if not val:
        return []
    else:
        return [s.strip() for s in val.split('|')]


def parse_sabdab_resolution(val):
    if val == 'NOT' or not val or val != val:
        return None
    elif isinstance(val, str) and ',' in val:
        return float(val.split(',')[0].strip())
    else:
        return float(val)


def _aa_tensor_to_sequence(aa):
    return ''.join([Polypeptide.index_to_one(a.item()) for a in aa.flatten()])


def _label_heavy_chain_cdr(data, seq_map, max_cdr3_length=30):
    if data is None or seq_map is None:
        return data, seq_map

    # Add CDR labels
    cdr_flag = torch.zeros_like(data['aa'])
    for position, idx in seq_map.items():
        resseq = position[1]
        cdr_type = constants.ChothiaCDRRange.to_cdr('H', resseq)
        if cdr_type is not None:
            cdr_flag[idx] = cdr_type
    data['cdr_flag'] = cdr_flag

    # Add CDR sequence annotations
    data['H1_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.H1] )
    data['H2_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.H2] )
    data['H3_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.H3] )

    cdr3_length = (cdr_flag == constants.CDR.H3).sum().item()
    # Remove too long CDR3
    if cdr3_length > max_cdr3_length:
        cdr_flag[cdr_flag == constants.CDR.H3] = 0
        logging.warning(f'CDR-H3 too long {cdr3_length}. Removed.')
        return None, None

    # Filter: ensure CDR3 exists
    if cdr3_length == 0:
        logging.warning('No CDR-H3 found in the heavy chain.')
        return None, None

    return data, seq_map


def _label_light_chain_cdr(data, seq_map, max_cdr3_length=30):
    if data is None or seq_map is None:
        return data, seq_map
    cdr_flag = torch.zeros_like(data['aa'])
    for position, idx in seq_map.items():
        resseq = position[1]
        cdr_type = constants.ChothiaCDRRange.to_cdr('L', resseq)
        if cdr_type is not None:
            cdr_flag[idx] = cdr_type
    data['cdr_flag'] = cdr_flag

    data['L1_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.L1] )
    data['L2_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.L2] )
    data['L3_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.L3] )

    cdr3_length = (cdr_flag == constants.CDR.L3).sum().item()
    # Remove too long CDR3
    if cdr3_length > max_cdr3_length:
        cdr_flag[cdr_flag == constants.CDR.L3] = 0
        logging.warning(f'CDR-L3 too long {cdr3_length}. Removed.')
        return None, None

    # Ensure CDR3 exists
    if cdr3_length == 0:
        logging.warning('No CDRs found in the light chain.')
        return None, None

    return data, seq_map


def preprocess_sabdab_structure(task):
    entry = task['entry']
    pdb_path = task['pdb_path']

    parsed = {
        'id': entry['id'],
        'heavy': None,
        'heavy_seqmap': None,
        'light': None,
        'light_seqmap': None,
        'antigen': None,
        'antigen_seqmap': None,
        'y_value': entry.get('y_value', None),  # attach the y value
    }
    try:
        parser = PDB.PDBParser(QUIET=True)
        model = parser.get_structure(str(entry['id']), pdb_path)[0]
        if entry['H_chain'] is not None:
            (
                parsed['heavy'], 
                parsed['heavy_seqmap']
            ) = _label_heavy_chain_cdr(*parsers.parse_biopython_structure(
                model[entry['H_chain']],
                max_resseq = 113    # Chothia, end of Heavy chain Fv
            ))
        
        if entry['L_chain'] is not None:
            (
                parsed['light'], 
                parsed['light_seqmap']
            ) = _label_light_chain_cdr(*parsers.parse_biopython_structure(
                model[entry['L_chain']],
                max_resseq = 106    # Chothia, end of Light chain Fv
            ))

        if parsed['heavy'] is None and parsed['light'] is None:
            raise ValueError('Neither valid H-chain or L-chain is found.')
    
        if len(entry['ag_chains']) > 0:
            chains = [model[c] for c in entry['ag_chains']]
            (
                parsed['antigen'], 
                parsed['antigen_seqmap']
            ) = parsers.parse_biopython_structure(chains)

    except (
        PDBExceptions.PDBConstructionException, 
        parsers.ParsingException, 
        KeyError,
        ValueError,
        Exception,  # catch every exception, including PDB parsing errors
    ) as e:
        error_msg = '[{}] {}: {}'.format(
            task['id'], 
            e.__class__.__name__, 
            str(e)
        )
        logging.warning(error_msg)
        
        # write the detailed error log to file
        error_log_path = os.path.join(os.path.dirname(task['pdb_path']), '..', 'preprocessing_errors.log')
        if os.path.exists(error_log_path):
            with open(error_log_path, 'a') as f:
                f.write(f"{error_msg}\n")
        
        return None

    return parsed


class SAbDabDataset(Dataset):

    MAP_SIZE = 32*(1024*1024*1024)  # 32GB

    def __init__(
        self,
        summary_path = './data/sabdab_summary_all.tsv',
        chothia_dir = './data/all_structures/chothia',
        processed_dir = './data/processed',
        split = 'train',
        split_seed = 2022,
        id_list_path = None,
        exclude_id_list_path = None,   # JSON {"entry_ids":[...], "pdb_ids":[...]} or plaintext (one id/pdb per line)
        transform = None,
        reset = False,
        y_type = None,
    ):
        self.exclude_id_list_path = exclude_id_list_path
        self._excluded_entry_ids = set()
        self._excluded_pdb_ids = set()
        if exclude_id_list_path is not None:
            self._load_exclude_list(exclude_id_list_path)
        super().__init__()
        self.summary_path = summary_path
        self.chothia_dir = chothia_dir
        if not os.path.exists(chothia_dir):
            raise FileNotFoundError(
                f"SAbDab structures not found in {chothia_dir}. "
                "Please download them from http://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/archive/all/"
            )
        self.processed_dir = processed_dir
        os.makedirs(processed_dir, exist_ok=True)
        
        # set the y value
        self.y_type = y_type
        if y_type not in [None, 'pI', 'cdr_h3_hydrophobicity']:
            raise ValueError(f"y_type must be None, 'pI', or 'cdr_h3_hydrophobicity', got {y_type}")

        self.sabdab_entries = None
        self._load_sabdab_entries()

        self.db_conn = None
        self.db_ids = None
        self._load_structures(reset)

        self.clusters = None
        self.id_to_cluster = None
        self._load_clusters(reset)

        self.ids_in_split = None
        self._load_split(split, split_seed, id_list_path=id_list_path)

        self.transform = transform

    def _load_sabdab_entries(self):
        df = pd.read_csv(self.summary_path, sep='\t')
        entries_all = []
        for i, row in tqdm(
            df.iterrows(), 
            dynamic_ncols=True, 
            desc='Loading entries',
            total=len(df),
        ):
            entry_id = "{pdbcode}_{H}_{L}_{Ag}".format(
                pdbcode = row['pdb'],
                H = nan_to_empty_string(row['Hchain']),
                L = nan_to_empty_string(row['Lchain']),
                Ag = ''.join(split_sabdab_delimited_str(
                    nan_to_empty_string(row['antigen_chain'])
                ))
            )
            ag_chains = split_sabdab_delimited_str(
                nan_to_empty_string(row['antigen_chain'])
            )
            resolution = parse_sabdab_resolution(row['resolution'])
            
            # load the y value
            y_value = None
            if self.y_type == 'pI' and 'pI' in row:
                y_value = row['pI']
            elif self.y_type == 'cdr_h3_hydrophobicity' and 'cdr_h3_hydrophobicity' in row:
                y_value = row['cdr_h3_hydrophobicity']
            
            entry = {
                'id': entry_id,
                'pdbcode': row['pdb'],
                'H_chain': nan_to_none(row['Hchain']),
                'L_chain': nan_to_none(row['Lchain']),
                'ag_chains': ag_chains,
                'ag_type': nan_to_none(row['antigen_type']),
                'ag_name': nan_to_none(row['antigen_name']),
                'date': datetime.datetime.strptime(row['date'], '%m/%d/%y'),
                'resolution': resolution,
                'method': row['method'],
                'scfv': row['scfv'],
                'y_value': y_value,  # attach the y value
            }

            # Filtering
            if (
                (entry['ag_type'] in ALLOWED_AG_TYPES or entry['ag_type'] is None)
                and (entry['resolution'] is not None and entry['resolution'] <= RESOLUTION_THRESHOLD)
            ):
                entries_all.append(entry)
        self.sabdab_entries = entries_all

    def _load_structures(self, reset):
        if not os.path.exists(self._structure_cache_path) or reset:
            if os.path.exists(self._structure_cache_path):
                os.unlink(self._structure_cache_path)
            self._preprocess_structures()

        with open(self._structure_cache_path + '-ids', 'rb') as f:
            self.db_ids = pickle.load(f)
        self.sabdab_entries = list(
            filter(
                lambda e: e['id'] in self.db_ids,
                self.sabdab_entries
            )
        )

    @property
    def _structure_cache_path(self):
        return os.path.join(self.processed_dir, 'structures.lmdb')
        
    def _preprocess_structures(self):
        tasks = []
        pdb_not_found_count = 0
        
        for entry in self.sabdab_entries:
            pdb_path = os.path.join(self.chothia_dir, '{}.pdb'.format(entry['pdbcode']))
            if not os.path.exists(pdb_path):
                logging.warning(f"PDB not found: {pdb_path}")
                pdb_not_found_count += 1
                continue
            tasks.append({
                'id': entry['id'],
                'entry': entry,
                'pdb_path': pdb_path,
            })

        # counts before preprocessing
        total_entries = len(self.sabdab_entries)
        total_tasks = len(tasks)
        print(f"preprocessing start: {total_tasks} of {total_entries} entries to process (PDB not found: {pdb_not_found_count})")
        
        # error log file, with a timestamp
        timestamp = datetime.datetime.now().strftime("%y_%m_%d_%H%M")
        error_log_path = os.path.join(self.processed_dir, f'preprocessing_errors_{timestamp}.log')
        failed_pdbs_path = os.path.join(self.processed_dir, f'failed_pdbs_{timestamp}.txt')
        
        # initialise the error log
        with open(error_log_path, 'w') as f:
            f.write(f"Preprocessing Error Log - {datetime.datetime.now()}\n")
            f.write("="*50 + "\n\n")
        
        with open(failed_pdbs_path, 'w') as f:
            f.write(f"Failed PDB IDs - {datetime.datetime.now()}\n")
            f.write("="*30 + "\n\n")

        data_list = joblib.Parallel(
            n_jobs = max(joblib.cpu_count() // 2, 1),
        )(
            joblib.delayed(preprocess_sabdab_structure)(task)
            for task in tqdm(tasks, dynamic_ncols=True, desc='Preprocess')
        )

        # summarise the results
        successful_data = [data for data in data_list if data is not None]
        processing_failed_count = total_tasks - len(successful_data)
        total_failed_count = pdb_not_found_count + processing_failed_count
        
        print(f"preprocessing done: {len(successful_data)} succeeded")
        print(f"  - PDB not found: {pdb_not_found_count}")
        print(f"  - processing failed: {processing_failed_count}")
        print(f"  - total failed: {total_failed_count}")
        print(f"success rate: {len(successful_data)/total_tasks*100:.1f}% (of processed entries)")
        print(f"overall success rate: {len(successful_data)/total_entries*100:.1f}% (of all entries)")
        
        # record the failed files in the log
        failed_pdbs = []
        for i, data in enumerate(data_list):
            if data is None:
                failed_pdbs.append(tasks[i]['id'])
        
        with open(failed_pdbs_path, 'a') as f:
            for pdb_id in failed_pdbs:
                f.write(f"{pdb_id}\n")
        
        # also save the statistics to the log file
        with open(error_log_path, 'a') as f:
            f.write(f"preprocessing statistics:\n")
            f.write(f"- total entries: {total_entries}\n")
            f.write(f"- PDB not found: {pdb_not_found_count}\n")
            f.write(f"- to process: {total_tasks}\n")
            f.write(f"- succeeded: {len(successful_data)}\n")
            f.write(f"- processing failed: {processing_failed_count}\n")
            f.write(f"- total failed: {total_failed_count}\n")
            f.write(f"- success rate: {len(successful_data)/total_tasks*100:.1f}%\n")
            f.write(f"- overall success rate: {len(successful_data)/total_entries*100:.1f}%\n\n")
            f.write(f"failed PDB IDs:\n")
            for pdb_id in failed_pdbs:
                f.write(f"- {pdb_id}\n")

        db_conn = lmdb.open(
            self._structure_cache_path,
            map_size = self.MAP_SIZE,
            create=True,
            subdir=False,
            readonly=False,
        )
        ids = []
        with db_conn.begin(write=True, buffers=True) as txn:
            for data in tqdm(successful_data, dynamic_ncols=True, desc='Write to LMDB'):
                ids.append(data['id'])
                txn.put(data['id'].encode('utf-8'), pickle.dumps(data))

        with open(self._structure_cache_path + '-ids', 'wb') as f:
            pickle.dump(ids, f)

    @property
    def _cluster_path(self):
        return os.path.join(self.processed_dir, 'cluster_result_cluster.tsv')

    def _load_clusters(self, reset):
        if not os.path.exists(self._cluster_path) or reset:
            self._create_clusters()

        clusters, id_to_cluster = {}, {}
        with open(self._cluster_path, 'r') as f:
            for line in f.readlines():
                cluster_name, data_id = line.split()
                if cluster_name not in clusters:
                    clusters[cluster_name] = []
                clusters[cluster_name].append(data_id)
                id_to_cluster[data_id] = cluster_name
        self.clusters = clusters
        self.id_to_cluster = id_to_cluster

    def _create_clusters(self):
        cdr_records = []
        for id in self.db_ids:
            structure = self.get_structure(id)
            if structure['heavy'] is not None:
                cdr_records.append(SeqRecord.SeqRecord(
                    Seq.Seq(structure['heavy']['H3_seq']),
                    id = structure['id'],
                    name = '',
                    description = '',
                ))
            elif structure['light'] is not None:
                cdr_records.append(SeqRecord.SeqRecord(
                    Seq.Seq(structure['light']['L3_seq']),
                    id = structure['id'],
                    name = '',
                    description = '',
                ))
        fasta_path = os.path.join(self.processed_dir, 'cdr_sequences.fasta')
        SeqIO.write(cdr_records, fasta_path, 'fasta')

        cmd = ' '.join([
            'mmseqs', 'easy-cluster',
            os.path.realpath(fasta_path),
            'cluster_result', 'cluster_tmp',
            '--min-seq-id', '0.5',
            '-c', '0.8',
            '--cov-mode', '1',
        ])
        subprocess.run(cmd, cwd=self.processed_dir, shell=True, check=True)

    def _load_exclude_list(self, path):
        import json
        try:
            with open(path) as f:
                obj = json.load(f)
            self._excluded_entry_ids = set(obj.get('entry_ids', []))
            self._excluded_pdb_ids = set(obj.get('pdb_ids', []))
        except json.JSONDecodeError:
            with open(path) as f:
                lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith('#')]
            for ln in lines:
                if '_' in ln:
                    self._excluded_entry_ids.add(ln)
                else:
                    self._excluded_pdb_ids.add(ln)
        print(f"[SAbDabDataset] Exclude list loaded from {path}: "
              f"{len(self._excluded_entry_ids)} entry_ids, {len(self._excluded_pdb_ids)} pdb_ids")

    def _apply_exclude(self, ids):
        if not self._excluded_entry_ids and not self._excluded_pdb_ids:
            return ids
        keep = []
        for eid in ids:
            if eid in self._excluded_entry_ids:
                continue
            pdb = eid.split('_')[0] if '_' in eid else eid
            if pdb in self._excluded_pdb_ids:
                continue
            keep.append(eid)
        removed = len(ids) - len(keep)
        if removed > 0:
            print(f"[SAbDabDataset] Excluded {removed} ids from split (RAbD58 leakage filter)")
        return keep

    def _load_split(self, split, split_seed, id_list_path=None):
        assert split in ('train', 'val', 'test', 'all', 'custom')
        if split == 'all':
            self.ids_in_split = [entry['id'] for entry in self.sabdab_entries]
            return
        if split == 'custom':
            if id_list_path is None:
                raise ValueError('split="custom" requires id_list_path.')
            with open(id_list_path, 'r') as f:
                ids_requested = [line.strip() for line in f if line.strip()]
            ids_available = set(entry['id'] for entry in self.sabdab_entries)
            self.ids_in_split = [id_ for id_ in ids_requested if id_ in ids_available]
            missing = [id_ for id_ in ids_requested if id_ not in ids_available]
            if len(self.ids_in_split) == 0:
                raise ValueError(
                    f'No entries from id_list_path matched the loaded dataset: {id_list_path}'
                )
            if missing:
                print(
                    f'[SAbDabDataset] Warning: {len(missing)} IDs from custom split were not found '
                    f'in the loaded dataset. Example: {missing[:5]}'
                )
            return
        ids_test = [
            entry['id']
            for entry in self.sabdab_entries
            if entry['ag_name'] in TEST_ANTIGENS
        ]
        test_relevant_clusters = set([self.id_to_cluster[id] for id in ids_test])

        ids_train_val = [
            entry['id']
            for entry in self.sabdab_entries
            if self.id_to_cluster[entry['id']] not in test_relevant_clusters
        ]
        random.Random(split_seed).shuffle(ids_train_val)
        if split == 'test':
            self.ids_in_split = ids_test
        elif split == 'val':
            self.ids_in_split = ids_train_val[:20]
        else:
            self.ids_in_split = ids_train_val[20:]
        # Apply RAbD58 / external exclude filter (leakage prevention)
        self.ids_in_split = self._apply_exclude(self.ids_in_split)

    def _connect_db(self):
        if self.db_conn is not None:
            return
        self.db_conn = lmdb.open(
            self._structure_cache_path,
            map_size=self.MAP_SIZE,
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def get_structure(self, id):
        self._connect_db()
        with self.db_conn.begin() as txn:
            return pickle.loads(txn.get(id.encode()))

    def __len__(self):
        return len(self.ids_in_split)

    def __getitem__(self, index):
        id = self.ids_in_split[index]
        data = self.get_structure(id)
        
        # handle the label y only when y_type is set
        y_value = None
        if self.y_type is not None:
            if 'y_value' not in data:
                raise ValueError(f"y_type mode requires y_value in data, but not found for id: {id}")

            y_value = data['y_value']

            if y_value is None or pd.isna(y_value):
                raise ValueError(f"y_type mode requires valid y_value, but got None/NaN for id: {id}")
        
        if self.transform is not None:
            data = self.transform(data)
        
        # attach the y value after the transforms
        if self.y_type is not None and y_value is not None:
            data['y'] = torch.tensor([y_value], dtype=torch.float32)
        
        return data


@register_dataset('sabdab')
def get_sabdab_dataset(cfg, transform):
    return SAbDabDataset(
        summary_path = cfg.summary_path,
        chothia_dir = cfg.chothia_dir,
        processed_dir = cfg.processed_dir,
        split = cfg.split,
        split_seed = cfg.get('split_seed', 2022),
        id_list_path = cfg.get('id_list_path'),
        exclude_id_list_path = cfg.get('exclude_id_list_path'),
        transform = transform,
        y_type = cfg.get('y_type'),
    )


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=str, default='train')
    parser.add_argument('--processed_dir', type=str, default='./data/processed')
    parser.add_argument('--reset', action='store_true', default=False)
    args = parser.parse_args()
    if args.reset:
        sure = input('Sure to reset? (y/n): ')
        if sure != 'y':
            exit()
    dataset = SAbDabDataset(
        processed_dir=args.processed_dir,
        split=args.split, 
        reset=args.reset
    )
    print(dataset[0])
    print(len(dataset), len(dataset.clusters))
