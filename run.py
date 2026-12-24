import argparse
import random
import numpy as np
import torch


def boolean(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('1', 'true', 'yes'):
        return True
    if value.lower() in ('0', 'false', 'no'):
        return False
    raise argparse.ArgumentTypeError('use true/false or 1/0')


def main():
    parser = argparse.ArgumentParser(description='SCPaT')
    parser.add_argument('--task_name', choices=['long_term_forecast', 'short_term_forecast'], default='long_term_forecast')
    parser.add_argument('--is_training', type=int, choices=[0, 1], default=1)
    parser.add_argument('--model', choices=['SCPaT'], default='SCPaT')
    parser.add_argument('--model_id', default='SCPaT')
    parser.add_argument('--data', default='ETTh1')
    parser.add_argument('--root_path', default='./data')
    parser.add_argument('--data_path', default='ETTh1.csv')
    parser.add_argument('--features', choices=['M', 'MS', 'S'], default='M')
    parser.add_argument('--target', default='OT')
    parser.add_argument('--freq', default='h')
    parser.add_argument('--checkpoints', default='./checkpoints')
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=.1)
    parser.add_argument('--activation', default='gelu')
    parser.add_argument('--embed', default='timeF')
    parser.add_argument('--factor', type=int, default=3)
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=None)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--use_norm', type=int, choices=[0, 1], default=1)
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=.0001)
    parser.add_argument('--grad_clip', type=float, default=0.)
    parser.add_argument('--loss', default='MSE')
    parser.add_argument('--lradj', default='type1')
    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--use_gpu', type=boolean, default=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use_multi_gpu', action='store_true')
    parser.add_argument('--devices', default='0,1')
    parser.add_argument('--use_amp', action='store_true')
    parser.add_argument('--inverse', action='store_true')
    parser.add_argument('--des', default='Exp')
    parser.add_argument('--seasonal_patterns', default='Monthly')
    parser.add_argument('--augmentation_ratio', type=int, choices=[0], default=0)
    parser.add_argument('--alpha', type=float, default=.1)
    parser.add_argument('--top_p', type=float, default=.5)
    parser.add_argument('--max_unit_length', type=int, default=None)
    parser.add_argument('--boundary_threshold', type=float, default=.01)
    parser.add_argument('--stability_penalty', type=float, default=.1)
    parser.add_argument('--num_experts', type=int, default=4)
    args = parser.parse_args()
    if args.label_len > args.seq_len or min(args.seq_len, args.pred_len, args.itr, args.train_epochs, args.patience) < 1:
        parser.error('require positive lengths, itr, epochs and patience, with label_len <= seq_len')
    args.use_gpu = args.use_gpu and torch.cuda.is_available()
    args.device_ids = [int(value) for value in args.devices.split(',')]
    if args.use_gpu and args.use_multi_gpu:
        args.gpu = args.device_ids[0]
    if args.data != 'm4' and args.loss.upper() != 'MSE':
        parser.error('the paper forecasting objective for these datasets is MSE')
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
    experiment_class = Exp_Long_Term_Forecast

    print(args)
    for repetition in range(args.itr):
        seed = args.seed + repetition
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if args.use_gpu:
            torch.cuda.manual_seed_all(seed)
        args.current_seed = seed
        experiment = experiment_class(args)
        setting = f'{args.model_id}_{args.model}_{args.data}_{args.features}_L{args.seq_len}_H{args.pred_len}_d{args.d_model}_h{args.n_heads}_e{args.e_layers}_seed{seed}_{args.des}'
        if args.is_training:
            experiment.train(setting)
        experiment.test(setting, test=not args.is_training)
        del experiment
        if args.use_gpu:
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
