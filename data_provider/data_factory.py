import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_PEMS, Dataset_Solar

data_dict = {'ETTh1': Dataset_ETT_hour, 'ETTh2': Dataset_ETT_hour,
             'ETTm1': Dataset_ETT_minute, 'ETTm2': Dataset_ETT_minute,
             'custom': Dataset_Custom, 'PEMS': Dataset_PEMS, 'Solar': Dataset_Solar}


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def data_provider(args, flag):
    if flag not in ('train', 'val', 'test'):
        raise ValueError('flag must be train, val or test')
    data_class = data_dict[args.data]
    dataset = data_class(args=args,
        root_path=args.root_path, data_path=args.data_path, flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len], features=args.features,
        target=args.target, timeenc=int(args.embed == 'timeF'), freq=args.freq, seasonal_patterns=args.seasonal_patterns)
    if len(dataset) <= 0:
        raise ValueError(f'{flag} split has insufficient observations for the requested history and horizon')
    training = flag == 'train'
    drop_last = bool(getattr(args, 'drop_last', False)) if training else False
    if drop_last and len(dataset) < args.batch_size:
        raise ValueError('drop_last would discard every training sample')
    generator = torch.Generator().manual_seed(getattr(args, 'current_seed', args.seed))
    options = dict(batch_size=args.batch_size, shuffle=training, drop_last=drop_last,
                   num_workers=args.num_workers, pin_memory=bool(args.use_gpu),
                   worker_init_fn=seed_worker, generator=generator)
    if args.num_workers > 0:
        options.update(persistent_workers=True, prefetch_factor=getattr(args, 'prefetch_factor', 2))
    print(flag, len(dataset))
    return dataset, DataLoader(dataset, **options)
