import argparse
import collections
import shutil
from pathlib import Path

import torch
import importlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import SubsetRandomSampler

import data_loader.data_loaders as module_data
from data_loader.data_loaders import TextDataset
import model.loss as module_loss
import model.metric as module_metric
import model.model as module_arch
from parse_config import ConfigParser
from utils import prepare_device, set_reproducibility


def main(config, output_folder=None):
    # fix random seeds for reproducibility
    SEED = int(config['seed'] or 42)
    set_reproducibility(SEED)

    logger = config.get_logger('train')
    logger.info(f'{SEED=}')

    trainer_name = config['trainer_name']
    module = importlib.import_module('trainer')
    trainer_class = getattr(module, trainer_name)
    print(f'Loaded trainer {trainer_class.__name__}')

    # setup data_loader instances
    batch_size = config['batch_size'] or 64
    dataset_list = []

    i = 1
    while f'dataset{i}' in config:
        dataset = config.init_obj(f'dataset{i}', module_data)
        dataset_name = config[f'dataset{i}/name'] or f'dataset{i}'
        budget_size = config['budget_size'] or 300

        logger.info(f'Loading dataset {dataset_name}')

        fake_dataset = dataset.data[dataset.data['label'] == 1]
        real_dataset = dataset.data[dataset.data['label'] == 0]
        idx_train_real, idx_adapt_real = train_test_split(range(len(real_dataset)),
                                                          test_size=int(budget_size // 2),
                                                          random_state=SEED)
        idx_train_fake, idx_adapt_fake = train_test_split(range(len(fake_dataset)),
                                                          test_size=int(budget_size // 2),
                                                          random_state=SEED)
        df_train = pd.concat((real_dataset.iloc[idx_train_real],
                              fake_dataset.iloc[idx_train_fake]), ignore_index=True)
        df_adapt = pd.concat((real_dataset.iloc[idx_adapt_real],
                              fake_dataset.iloc[idx_adapt_fake]), ignore_index=True)
        train_dataset = TextDataset(df_train)
        adapt_dataset = TextDataset(df_adapt)

        train_loader = config.init_obj(f'dataset{i}_loader', module_data,
                                       dataset=train_dataset,
                                       batch_size=batch_size,
                                       shuffle=True)
        adapt_loader = config.init_obj(f'dataset{i}_loader', module_data,
                                       dataset=adapt_dataset,
                                       batch_size=batch_size,
                                       shuffle=True)
        # common test for all exps, so we use train+adapt split
        test_loader = config.init_obj(f'dataset{i}_loader', module_data, dataset=train_dataset, batch_size=1024)

        i += 1
        dataset_list.append((train_loader, adapt_loader, test_loader, dataset_name))

    # prepare for (multi-device) GPU training
    device, device_ids = prepare_device(config['n_gpu'])

    # get function handles of loss and metrics
    metrics = [getattr(module_metric, met) for met in config['metrics']]

    trainer = trainer_class(metric_ftns=metrics, config=config, device=device,
                            dataset_list=dataset_list)

    logger.info('Start Training')
    trainer.train()
    logger.info('END Training')

    if output_folder and Path(output_folder).parent.exists():
        print('Save models folder in', output_folder)
        dest_folder = Path(output_folder)
        if dest_folder.exists():
            shutil.rmtree(dest_folder)

        shutil.copytree(trainer.checkpoint_dir, dest_folder)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')

    # custom cli options to modify configuration from default values given in json file.
    CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
    options = [
        CustomArgs(['--lr', '--learning_rate'], type=float, target='optimizer;args;lr'),
        CustomArgs(['--bs', '--batch_size'], type=int, target='batch_size'),
        CustomArgs(['--seed'], type=int, target='seed'),
        CustomArgs(['--output_folder'], type=str, target='output_folder'),
        CustomArgs(['--input_folder'], type=str, target='input_folder'),
        CustomArgs(['--lambda_l1_gate'], type=float, target='loss;lambda_l1_gate'),
        CustomArgs(['--lambda_expert_loss'], type=float, target='loss;lambda_expert_loss'),
        CustomArgs(['--lambda_domain_loss'], type=float, target='loss;lambda_domain_loss'),
        CustomArgs(['--loss_l1_base_model'], type=float, target='loss_l1_base_model'),
        CustomArgs(['--dropout_base_model'], type=float, target='dropout_base_model')
    ]
    config = ConfigParser.from_args(args, options)
    main(config, config['output_folder'])
