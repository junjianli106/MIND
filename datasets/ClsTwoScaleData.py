# coding=utf-8
"""
ClsTwoScaleData: two-magnification classification dataset.
- Low magnification (`data_low_dir`): slide/entity-level features.
- High magnification (`data_high_dir`): patch features used by the cell-level semantic branch.
Each sample returns `((feat_low, feat_high), label)`.
"""
import os
import torch
import pandas as pd
import torch.utils.data as data


class ClsTwoScaleData(data.Dataset):
    def __init__(self, dataset_cfg=None, state=None):
        self.__dict__.update(locals())
        self.dataset_cfg = dataset_cfg

        self.nfolds = self.dataset_cfg.nfold
        self.fold = self.dataset_cfg.fold
        self.feature_low_path = self.dataset_cfg.data_low_dir
        self.feature_high_path = self.dataset_cfg.data_high_dir
        self.csv_dir = os.path.join(self.dataset_cfg.label_dir, f'fold{self.fold}.csv')
        self.slide_data = pd.read_csv(self.csv_dir)

        self.is_nsclc = 'NSCLC' in str(self.feature_low_path) or 'NSCLC' in str(self.feature_high_path)

        n_shot = getattr(self.dataset_cfg, 'n_shot', 1)
        sampling_seed = int(getattr(self.dataset_cfg, 'sampling_seed', 0))
        label_dir = self.dataset_cfg.label_dir

        if state == 'train':
            shot_samples_dir = os.path.join(label_dir, 'shot_samples')
            os.makedirs(shot_samples_dir, exist_ok=True)
            shot_samples_file = os.path.join(
                shot_samples_dir,
                f'fold{self.fold}_shot{n_shot}_seed{sampling_seed}.csv',
            )

            if os.path.exists(shot_samples_file):
                selected_df = pd.read_csv(shot_samples_file)
                self.data = selected_df['train_slide_id']
                self.label = selected_df['train_label']
            else:
                train_df = pd.DataFrame({
                    'train_slide_id': self.slide_data['train_slide_id'].dropna(),
                    'train_label': self.slide_data['train_label'].dropna(),
                }).reset_index(drop=True)
                selected_data = []
                for _, group in train_df.groupby('train_label'):
                    selected_samples = group.sample(
                        n=min(n_shot, len(group)), random_state=sampling_seed
                    )
                    selected_data.append(selected_samples)
                selected_df = pd.concat(selected_data).reset_index(drop=True)
                selected_df.to_csv(shot_samples_file, index=False)
                self.data = selected_df['train_slide_id']
                self.label = selected_df['train_label']

        if state == 'val':
            self.data = self.slide_data['val_slide_id'].dropna().reset_index(drop=True)
            self.label = self.slide_data['val_label'].dropna().reset_index(drop=True)
        if state == 'test':
            self.data = self.slide_data['test_slide_id'].dropna().reset_index(drop=True)
            self.label = self.slide_data['test_label'].dropna().reset_index(drop=True)

        splits = [self.data, self.label]
        self.split_data = pd.concat(splits, ignore_index=True, axis=1)
        self.split_data.columns = ['slide_id', 'label']
        self.slide_id = self.split_data['slide_id'].values
        self.label = self.split_data['label'].values

    def _path_for_slide(self, base_path, slide_id, label):
        path = base_path
        slide_id = str(slide_id).replace('.0', '') if 'UBC' in str(path) else str(slide_id)
        if self.is_nsclc:
            nsclc_map = {0: 'LUAD', 1: 'LUSC'}
            path = path.replace('NSCLC', nsclc_map.get(int(label), 'LUAD'))
        return os.path.join(path, f'{slide_id}.pt')

    def __len__(self):
        return len(self.split_data)

    def __getitem__(self, idx):
        slide_id = str(self.slide_id[idx])
        label = int(self.label[idx])

        path_low = self._path_for_slide(self.feature_low_path, slide_id, label)
        path_high = self._path_for_slide(self.feature_high_path, slide_id, label)

        try:
            feat_low = torch.load(path_low)
            feat_high = torch.load(path_high)
        except Exception as e:
            raise FileNotFoundError(
                f"ClsTwoScaleData: failed to load slide_id={slide_id}, "
                f"low={path_low}, high={path_high}, err={e}"
            ) from e

        if isinstance(feat_low, (list, tuple)):
            feat_low = feat_low[0] if len(feat_low) > 0 else torch.tensor([])
        if isinstance(feat_high, (list, tuple)):
            feat_high = feat_high[0] if len(feat_high) > 0 else torch.tensor([])
        if not isinstance(feat_low, torch.Tensor):
            feat_low = torch.tensor(feat_low, dtype=torch.float32)
        if not isinstance(feat_high, torch.Tensor):
            feat_high = torch.tensor(feat_high, dtype=torch.float32)

        return (feat_low, feat_high), label
