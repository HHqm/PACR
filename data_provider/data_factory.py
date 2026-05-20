from torch.utils.data import DataLoader

from data_provider.data_loader import (
    Dataset_Custom,
    Dataset_ETT_hour,
    Dataset_ETT_minute,
    Dataset_PEMS,
    Dataset_Pred,
    Dataset_Solar,
)


data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'Solar': Dataset_Solar,
    'PEMS': Dataset_PEMS,
}


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    if flag == 'test':
        shuffle_flag = False
        drop_last = bool(getattr(args, 'test_drop_last', 0))
        batch_size = getattr(args, 'test_batch_size', 0) or args.batch_size
        freq = args.freq
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
        Data = Dataset_Pred
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq,
        cycle=getattr(args, 'cycle', 1),
    )
    print(flag, len(data_set))
    loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle_flag,
        'num_workers': args.num_workers,
        'drop_last': drop_last,
        'pin_memory': bool(getattr(args, 'pin_memory', 0) and getattr(args, 'use_gpu', False)),
    }
    if args.num_workers > 0:
        loader_kwargs['persistent_workers'] = bool(getattr(args, 'persistent_workers', 1))
        loader_kwargs['prefetch_factor'] = getattr(args, 'prefetch_factor', 2)

    data_loader = DataLoader(data_set, **loader_kwargs)
    return data_set, data_loader
