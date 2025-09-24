import copy
import re
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, SubsetRandomSampler
from tqdm import tqdm
import os

from data_loader.data_loaders import TextDataset, create_fast_dataloader_from_dataset, \
    TextDatasetWithSource, TextDatasetWithMapper
from logger import TensorboardWriter
from model.loss import BinaryCrossEntropy, MoELoss, LossResult, MoEBCELoss, MoELossWithDomain, \
    LossResultWithDomain, l1_loss, L1LossBetweenModels
from model.metric import get_label_classification_report, classification_report
from model.model import BaseClassifier, MoE, MaxProbabilityModel, MoESparseModel, \
    MoEWithDomainDetector, TextClassifierModel, SimpleAEMapper, MoEWithDomainDetectorAndInputRapp
from utils.merging import get_models, get_models_v2
from utils.util import set_reproducibility
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from utils import MetricTracker, save_results_to_file
from sklearn.metrics import classification_report as classification_report_sklearn
from sklearn.utils.class_weight import compute_class_weight

def save_model(model, f_name):
    print('save model to', f_name)
    current_device = next(model.parameters()).device
    torch.save(model.cpu().state_dict(), f_name)
    model.to(current_device)

def reset_weights(m):
  """
    Try resetting model weights to avoid
    weight leakage.
  """
  for layer in m.children():
      if hasattr(layer, 'reset_parameters'):
          print(f'Reset trainable parameters of layer = {layer}')
          layer.reset_parameters()


def create_adapt_dataset(train_loader, num_samples=100):
    """Create a subset of train_loader"""
    df = train_loader.dataset.data
    idx_train = train_loader.sampler.indices

    train_sampled, _ = train_test_split(
        idx_train,
        train_size=num_samples,
        stratify=df.iloc[idx_train]['label']
    )

    sampled_loader = DataLoader(TextDataset(df),
                                batch_size=16,
                                sampler=SubsetRandomSampler(train_sampled))

    return sampled_loader


class TrainerCrossDomainMoeBaseModel:
    """
    Trainer class for cross-domain moe architecture
    """
    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) == 5
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']

        self.start_epoch = 1

        self.checkpoint_dir = config.save_dir

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])

        self.dataset1_train, self.dataset1_adapt = dataset_list[0]
        self.dataset2_train, self.dataset2_adapt = dataset_list[1]
        self.dataset3_train, self.dataset3_adapt = dataset_list[2]
        self.dataset4_train, self.dataset4_adapt = dataset_list[3]
        self.dataset5_train, self.dataset5_adapt = dataset_list[4]

        self.log_step = int(np.sqrt(self.dataset1_train.batch_size))

        metric_names = get_label_classification_report()
        print('USE ONLY', *metric_names)

        m = [f'train_{c}/loss' for c in 'ABCDE']
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'train_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]

        m += [f'adapt_{i}_{j}/loss' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E']  if i!=j]
        m += [f'adapt_{i}_{j}/loss_epoch' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E']  if i!=j]
        m += [f'adapt_{i}_{j}/metrics/{m}' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E']  if i!=j for m in get_label_classification_report()]
        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/loss' for c in 'ABCDE']
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]
        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def train(self):
        self.training_step = 0
        batch_size_1 = self.config['dataset1_train_loader/args/batch_size'] or 16
        batch_size_2 = self.config['dataset2_train_loader/args/batch_size'] or 16
        batch_size_3 = self.config['dataset3_train_loader/args/batch_size'] or 16
        batch_size_4 = self.config['dataset4_train_loader/args/batch_size'] or 16
        batch_size_5 = self.config['dataset5_train_loader/args/batch_size'] or 16
        batch_size_fine = self.config['dataset1_adapt_loader/args/batch_size']

        loss_function = BinaryCrossEntropy()
        modelA = self.train_on_dataset(self.dataset1_train, self.dataset1_adapt, batch_size_1, loss_function,
                                       log_prefix='A')
        self.adapt_on_dataset(self.dataset2_adapt, batch_size_fine, modelA, loss_function,
                              log_prefix='A_B')
        self.adapt_on_dataset(self.dataset3_adapt, batch_size_fine, modelA, loss_function,
                                        log_prefix='A_C')
        self.adapt_on_dataset(self.dataset4_adapt, batch_size_fine, modelA, loss_function,
                                        log_prefix='A_D')
        self.adapt_on_dataset(self.dataset5_adapt, batch_size_fine, modelA, loss_function,
                                        log_prefix='A_E')

        loss_function = BinaryCrossEntropy()
        modelB = self.train_on_dataset(self.dataset2_train, self.dataset2_adapt, batch_size_2, loss_function, log_prefix='B')
        self.adapt_on_dataset(self.dataset1_adapt, batch_size_fine, modelB, loss_function,
                                         log_prefix='B_A')
        self.adapt_on_dataset(self.dataset3_adapt, batch_size_fine, modelB, loss_function,
                                         log_prefix='B_C')
        self.adapt_on_dataset(self.dataset4_adapt, batch_size_fine, modelB, loss_function,
                                         log_prefix='B_D')
        self.adapt_on_dataset(self.dataset5_adapt, batch_size_fine, modelB, loss_function,
                                         log_prefix='B_E')

        loss_function = BinaryCrossEntropy()
        modelC = self.train_on_dataset(self.dataset3_train, self.dataset3_adapt, batch_size_3, loss_function, log_prefix='C')
        self.adapt_on_dataset(self.dataset1_adapt, batch_size_fine, modelC, loss_function,
                                         log_prefix='C_A')
        self.adapt_on_dataset(self.dataset2_adapt, batch_size_fine, modelC, loss_function,
                                         log_prefix='C_B')
        self.adapt_on_dataset(self.dataset4_adapt, batch_size_fine, modelC, loss_function,
                                         log_prefix='C_D')
        self.adapt_on_dataset(self.dataset5_adapt, batch_size_fine, modelC, loss_function,
                                         log_prefix='C_E')

        loss_function = BinaryCrossEntropy()
        modelD = self.train_on_dataset(self.dataset4_train, self.dataset4_adapt, batch_size_4, loss_function, log_prefix='D')
        self.adapt_on_dataset(self.dataset1_adapt, batch_size_fine, modelD, loss_function,
                                         log_prefix='D_A')
        self.adapt_on_dataset(self.dataset2_adapt, batch_size_fine, modelD, loss_function,
                                         log_prefix='D_B')
        self.adapt_on_dataset(self.dataset3_adapt, batch_size_fine, modelD, loss_function,
                                         log_prefix='D_C')
        self.adapt_on_dataset(self.dataset5_adapt, batch_size_fine, modelD, loss_function,
                                         log_prefix='D_E')

        loss_function = BinaryCrossEntropy()
        modelE = self.train_on_dataset(self.dataset5_train, self.dataset5_adapt, batch_size_5, loss_function, log_prefix='E')
        self.adapt_on_dataset(self.dataset1_adapt, batch_size_fine, modelE, loss_function,
                                         log_prefix='E_A')
        self.adapt_on_dataset(self.dataset2_adapt, batch_size_fine, modelE, loss_function,
                                         log_prefix='E_B')
        self.adapt_on_dataset(self.dataset3_adapt, batch_size_fine, modelE, loss_function,
                                        log_prefix='E_C')
        self.adapt_on_dataset(self.dataset4_adapt, batch_size_fine, modelE, loss_function,
                                         log_prefix='E_D')

    def train_on_dataset(self, dataset, valdataset, batch_size, loss_function, num_epochs=100, log_prefix='A'):
        best_loss = np.inf

        filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
        trainloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        valloader = torch.utils.data.DataLoader(valdataset, batch_size=batch_size)
        len_epoch = len(trainloader)

        network = BaseClassifier(self.text_embedding_size).to(self.device)
        network.apply(reset_weights)

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = [0]
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(trainloader):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                logit = network(inputs)
                loss = loss_function(F.sigmoid(logit), targets)
                loss.backward()
                optimizer.step()

                current_loss[0] += loss.item()

                self.writer.set_step(self.training_step)
                self.training_step += 1
                self.train_metrics.update(f'train_{log_prefix}/loss', loss.item())
                batch_number += 1

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss[0] / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            # val_loss = self.evaluate(loss_function, network, valloader, log_prefix=log_prefix)
            loss_batch = current_loss[0] / batch_number
            if loss_batch < best_loss:
                best_loss = loss_batch
                save_model(network, filename)

        self.logger.info('Training process has finished.')

        if Path(filename).exists():
            best_model = network.set_state_dict(torch.load(filename)).to(self.device)
        else:
            best_model = network

        return best_model

    def evaluate(self, loss_function, network, loader, log_prefix='A'):
        current_loss = 0.
        network.eval()

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                logit = network(inputs)
                loss = loss_function(F.sigmoid(logit), targets)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                self.valid_metrics.update(f'valid_{log_prefix}/loss', loss.item())

                current_loss += loss.item()

                output = F.sigmoid(logit)

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)

    def adapt_on_dataset(self, dataset, batch_size, network, loss_function, num_epochs=100, log_prefix='A'):
        trainloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        len_epoch = len(trainloader)

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = [0]
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(trainloader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                logit = network(inputs)
                loss = loss_function(F.sigmoid(logit), targets)
                loss.backward()
                optimizer.step()

                current_loss[0] += loss.item()

                self.writer.set_step(self.training_step)
                self.training_step += 1
                self.train_metrics.update(f'adapt_{log_prefix}/loss', loss.item())

                batch_number += 1

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train (adaptation) Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'adapt_{log_prefix}/loss_epoch', current_loss[0] / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'adapt_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

        self.logger.info('Training process has finished.')

        filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
        save_model(network, filename)

        return network


class TrainerBaseModel:
    """
    Trainer class for base model
    """
    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) == 5
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        self.loss_l1_base_model = config['loss_l1_base_model'] or 1e-5
        self.dropout = config['dropout_base_model'] or .2

        self.start_epoch = 1

        self.checkpoint_dir = config.save_dir

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])
        self.datasets = dataset_list

        self.log_step = int(np.sqrt(self.config['dataset1_train_loader/args/batch_size'] or 16))

        metric_names = get_label_classification_report()
        print('USE ONLY', *metric_names)

        m = [f'train_{c}/loss' for c in 'ABCDE']
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'train_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]

        m += [f'adapt_{i}_{j}/loss' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E']  if i!=j]
        m += [f'adapt_{i}_{j}/loss_epoch' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E']  if i!=j]
        m += [f'adapt_{i}_{j}/metrics/{m}' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E']  if i!=j for m in get_label_classification_report()]
        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/loss' for c in 'ABCDE']
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]
        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def compute_class_weights(self, df):
        y = df['label']
        class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y), y=y).tolist()

        self.logger.info(f'class_weights: {class_weights}')
        return class_weights

    def train(self):
        self.training_step = 0

        for i, (train_loader, _, _, _) in enumerate(self.datasets):
            _label = chr(ord('A') + i)

            class_weights = self.compute_class_weights(train_loader.dataset.data)
            loss_function = BinaryCrossEntropy(class_weights=class_weights)
            best_model_i = self.train_on_dataset(train_loader, loss_function, log_prefix=_label)

            for j in range(len(self.datasets)):
                if i != j:
                    adapted_label = chr(ord('A') + j)
                    _, adapt_loader, _, _ = self.datasets[j]
                    model_i = TextClassifierModel(self.text_embedding_size, dropout=self.dropout).to(self.device)
                    model_i.load_state_dict(best_model_i)

                    class_weights = self.compute_class_weights(adapt_loader.dataset.data)
                    loss_function = BinaryCrossEntropy(class_weights=class_weights)

                    self.adapt_on_dataset(adapt_loader, model_i, loss_function,
                                          log_prefix=_label + '_' + adapted_label)

    def train_on_dataset(self, trainloader, loss_function, log_prefix='A'):
        num_epochs = max(20, int(self.config['trainer/epochs'] // len(trainloader)))
        self.logger.info(f'Dataset: {log_prefix} -> num_epochs: {num_epochs}')
        best_loss = np.inf
        best_weights = None

        filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
        len_epoch = len(trainloader)

        network = TextClassifierModel(self.text_embedding_size, dropout=self.dropout).to(self.device)
        network.apply(reset_weights)

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = [0, 0, 0]
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(trainloader):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                y_pred = network(inputs)
                loss_bce = loss_function(y_pred, targets)
                loss_regularization = l1_loss(network, lambda_l1=self.loss_l1_base_model)
                loss = loss_bce + loss_regularization
                loss.backward()
                optimizer.step()

                current_loss[0] += loss.item()
                current_loss[1] += loss_bce.item()
                current_loss[2] += loss_regularization.item()

                self.writer.set_step(self.training_step)
                self.training_step += 1
                self.train_metrics.update(f'train_{log_prefix}/loss', loss.item())
                self.train_metrics.update(f'train_{log_prefix}/bce_loss', loss_bce.item())
                self.train_metrics.update(f'train_{log_prefix}/l1_loss', loss_regularization.item())
                batch_number += 1

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f} (BCE: {:.6f}) - (L1: {:.6f})'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item(), loss_bce.item(), loss_regularization.item()
                    ))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss[0] / batch_number)
            self.train_metrics.update(f'train_{log_prefix}/bce_loss_epoch',
                                      current_loss[1] / batch_number)
            self.train_metrics.update(f'train_{log_prefix}/l1_loss_epoch',
                                      current_loss[2] / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            valid_loss = current_loss[0] / batch_number
            if valid_loss < best_loss:
                best_loss = valid_loss
                save_model(network, filename)
                best_weights = network.state_dict()

        self.logger.info('Training process has finished.')

        return best_weights

    def evaluate(self, loss_function, network, loader, log_prefix='A'):
        current_loss = 0.
        network.eval()

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                output = network(inputs)
                loss = loss_function(output, targets)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                self.valid_metrics.update(f'valid_{log_prefix}/loss', loss.item())

                current_loss += loss.item()

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)

    def adapt_on_dataset(self, trainloader, network, loss_function, log_prefix='A'):
        num_epochs = max(20, int(self.config['trainer/epochs'] // len(trainloader)))
        len_epoch = len(trainloader)
        self.logger.info(f'Dataset: {log_prefix} -> num_epochs: {num_epochs}')

        best_loss = np.inf
        best_weights = None
        filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = [0, 0, 0]
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(trainloader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                output = network(inputs)
                bce_loss = loss_function(output, targets)
                regularization_loss = l1_loss(network, lambda_l1=self.loss_l1_base_model)
                loss = bce_loss + regularization_loss
                loss.backward()
                optimizer.step()

                current_loss[0] += loss.item()
                current_loss[1] += bce_loss.item()
                current_loss[2] += regularization_loss.item()

                self.writer.set_step(self.training_step)
                self.training_step += 1
                self.train_metrics.update(f'adapt_{log_prefix}/loss', loss.item())
                self.train_metrics.update(f'adapt_{log_prefix}/bce_loss', bce_loss.item())
                self.train_metrics.update(f'adapt_{log_prefix}/l1_loss', regularization_loss.item())

                batch_number += 1

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train (adaptation) Epoch: {} ({}%) Loss: {:.6f} (BCE: {:.6f}) - (L1: {:.6f})'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item(), bce_loss.item(), regularization_loss.item()))

            self.train_metrics.update(f'adapt_{log_prefix}/loss_epoch', current_loss[0] / batch_number)
            self.train_metrics.update(f'adapt_{log_prefix}/bce_loss_epoch', current_loss[1] / batch_number)
            self.train_metrics.update(f'adapt_{log_prefix}/l1_loss_epoch', current_loss[2] / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'adapt_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            valid_loss = current_loss[0] / batch_number
            if valid_loss < best_loss:
                best_loss = valid_loss
                save_model(network, filename)
                best_weights = network.state_dict()

        self.logger.info('Adapting process has finished.')

        # self.logger.info('Evaluate best model on the training set.')
        network.load_state_dict(best_weights)
        # self.evaluate(loss_function, network, trainloader, log_prefix)

class TrainerBaseModel2:
    """
    Trainer class for base model
    """

    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) == 5
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']

        self.start_epoch = 1

        self.checkpoint_dir = config.save_dir

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])
        self.datasets = dataset_list

        self.log_step = int(np.sqrt(self.config['dataset1_train_loader/args/batch_size'] or 16))

        m = [f'train_{c}/loss' for c in 'ABCDE']
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'train_{c}/main_loss' for c in 'ABCDE']
        m += [f'train_{c}/l1_loss' for c in 'ABCDE']

        m += [f'adapt_{i}_{j}/loss' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E'] if i != j]
        m += [f'adapt_{i}_{j}/loss_epoch' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E'] if i != j]
        m += [f'adapt_{i}_{j}/main_loss' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E'] if i != j]
        m += [f'adapt_{i}_{j}/l1_loss' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E'] if i != j]
        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/loss' for c in 'ABCDE']
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/main_loss' for c in 'ABCDE']
        m += [f'valid_{c}/l1_loss' for c in 'ABCDE']

        m += [f'valid_adapt_{i}_{j}/loss' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E'] if i != j]
        m += [f'valid_adapt_{i}_{j}/loss_epoch' for i in ['A', 'B', 'C', 'D', 'E']
              for j in ['A', 'B', 'C', 'D', 'E'] if i != j]

        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def compute_class_weights(self, df):
        y = df['label']
        class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y), y=y).tolist()

        self.logger.info(f'class_weights: {class_weights}')
        return class_weights

    def train(self):
        self.training_step = 0

        for i, (train_loader, _, test_loader, dataset_name) in enumerate(self.datasets):
            _label = chr(ord('A') + i)

            y = train_loader.dataset.data['label']
            class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y), y=y).tolist()
            loss_function = BinaryCrossEntropy(class_weights=class_weights)
            self.logger.info(f'DATASET {_label} classes {np.unique(y, return_counts=True)}, {class_weights=}')

            best_model_i = self.train_on_dataset(train_loader, test_loader, loss_function, log_prefix=_label)

            for j in range(len(self.datasets)):
                if i != j:
                    adapted_label = chr(ord('A') + j)
                    _, adapt_loader, adapt_test_loader, _ = self.datasets[j]

                    # y = adapt_loader.dataset.data['label']
                    # class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y), y=y).tolist()
                    # loss_function = BinaryCrossEntropy(class_weights=class_weights)
                    # self.logger.info(f'DATASET {_label}/{adapted_label} classes '
                    #                  f'{np.unique(y, return_counts=True)}, {class_weights=}')

                    model_i = TextClassifierModel(self.text_embedding_size).to(self.device)
                    model_i.load_state_dict(best_model_i)

                    class_weights = self.compute_class_weights(adapt_loader.dataset.data)
                    loss_function = BinaryCrossEntropy(class_weights=class_weights)

                    self.adapt_on_dataset(adapt_loader, adapt_test_loader, model_i, loss_function,
                                          log_prefix=_label + '_' + adapted_label)

    def train_on_dataset(self, trainloader, validloader, loss_function, log_prefix='A'):
        num_epochs = max(20, int(self.config['trainer/epochs'] // len(trainloader)))
        self.logger.info(f'Dataset: {log_prefix} -> num_epochs: {num_epochs}')
        best_loss = np.inf
        best_weights = None

        filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
        len_epoch = len(trainloader)

        network = TextClassifierModel(self.text_embedding_size).to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = [0]
            current_main_loss = [0]
            current_l1_loss = [0]
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(trainloader):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                y_pred = network(inputs)

                main_loss = loss_function(y_pred, targets)
                l1_regularization = l1_loss(network)
                loss = main_loss + l1_regularization

                loss.backward()
                optimizer.step()

                current_loss[0] += loss.item()
                current_main_loss[0] += main_loss.item()
                current_l1_loss[0] += l1_regularization.item()

                self.writer.set_step(self.training_step)
                self.training_step += 1
                self.train_metrics.update(f'train_{log_prefix}/loss', loss.item())
                self.train_metrics.update(f'train_{log_prefix}/main_loss', main_loss.item())
                self.train_metrics.update(f'train_{log_prefix}/l1_loss', l1_regularization.item())
                batch_number += 1

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f} (Main: {:.6f}, L1: {:.6f})'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item(),
                        main_loss.item(),
                        l1_regularization.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss[0] / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            # Evaluation phase during training
            valid_loss = self.evaluate(loss_function, network, validloader, log_prefix)

            if valid_loss < best_loss:
                best_loss = valid_loss
                save_model(network, filename)
                best_weights = network.state_dict()
                self.logger.info(f'New best model found at epoch {epoch} with training loss: {best_loss:.6f}')

        self.logger.info('Training process has finished.')

        # Final evaluation with best model
        if best_weights is not None:
            network.load_state_dict(best_weights)
            self.logger.info('Performing final evaluation with best model...')
            final_valid_loss = self.evaluate(loss_function, network, validloader, log_prefix + '_final')
            self.logger.info(f'Final validation loss: {final_valid_loss:.6f}')

        return best_weights

    def adapt_on_dataset(self, trainloader, validloader, network, loss_function, log_prefix='A'):
        num_epochs = max(20, int(self.config['trainer/epochs'] // len(trainloader)))
        self.logger.info(f'Dataset: {log_prefix} -> num_epochs: {num_epochs}')
        len_epoch = len(trainloader)
        best_adapt_loss = np.inf
        best_adapt_weights = None

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = [0]
            current_main_loss = [0]
            current_l1_loss = [0]
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(trainloader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                output = network(inputs)

                main_loss = loss_function(output, targets)
                l1_regularization = l1_loss(network)
                loss = main_loss + l1_regularization

                loss.backward()
                optimizer.step()

                current_loss[0] += loss.item()
                current_main_loss[0] += main_loss.item()
                current_l1_loss[0] += l1_regularization.item()

                self.writer.set_step(self.training_step)
                self.training_step += 1
                self.train_metrics.update(f'adapt_{log_prefix}/loss', loss.item())
                self.train_metrics.update(f'adapt_{log_prefix}/main_loss', main_loss.item())
                self.train_metrics.update(f'adapt_{log_prefix}/l1_loss', l1_regularization.item())

                batch_number += 1

                if batch_idx % self.log_step == 0:
                    self.logger.debug(
                        'Train (adaptation) Epoch: {} ({}%) Loss: {:.6f} (Main: {:.6f}, L1: {:.6f})'.format(
                            epoch,
                            f'{batch_idx / len_epoch * 100:.0f}',
                            loss.item(),
                            main_loss.item(),
                            l1_regularization.item()))

            avg_loss = current_loss[0] / batch_number
            self.train_metrics.update(f'adapt_{log_prefix}/loss_epoch', avg_loss)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'adapt_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            # Evaluation phase durante adaptation
            valid_adapt_log_prefix = f'adapt_{log_prefix}'
            valid_loss = self.evaluate(loss_function, network, validloader, f'adapt_{valid_adapt_log_prefix}')

            if valid_loss < best_adapt_loss:
                best_adapt_loss = valid_loss
                best_adapt_weights = network.state_dict()
                self.logger.info(f'New best adaptation model found at epoch {epoch} with loss: {best_adapt_loss:.6f}')

        self.logger.info('Adaptation process has finished.')
        filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
        if best_adapt_weights is not None:
            network.load_state_dict(best_adapt_weights)

        save_model(network, filename)

        self.logger.info('Performing final evaluation after adaptation with best model...')
        final_valid_loss = self.evaluate(loss_function, network, validloader,
                                         f'adapt_{log_prefix}_final')
        self.logger.info(f'Final adaptation validation loss: {final_valid_loss:.6f}')

        return best_adapt_weights

    def evaluate(self, loss_function, network, loader, log_prefix='A'):
        save_results = log_prefix.endswith('_final')
        current_loss = 0.
        network.eval()

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                output = network(inputs)

                loss = loss_function(output, targets)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                self.valid_metrics.update(f'valid_{log_prefix}/loss', loss.item())

                current_loss += loss.item()

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            report = classification_report_sklearn(y_true=all_targets, y_pred=all_outputs)
            self.logger.info(f'Evaluating {log_prefix}. Classification Report:\n{report}')

            # save results to file
            if save_results:
                desc_dict = {
                    'DATASET': log_prefix,
                    'run_name': self.config['name'],
                    'run_id': self.config.save_dir.name,
                }
                output_file = self.config.save_dir / 'base_model_results.xlsx'
                report = classification_report(output=all_outputs, target=all_targets)
                save_results_to_file(output_file, dict(report), desc_dict)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        avg_loss = current_loss / len(loader)

        self.logger.info(f'Validation - Total Loss: {avg_loss:.6f}')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        return avg_loss



class TrainerCrossDomainMoe:
    """
    Trainer class for cross-domain moe architecture
    """
    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) > 0
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        dir_path = Path(self.config['expert_model_dump_dir'])
        self.expert_model_dump = [ dir_path / x for x in self.config['expert_model_dump']]
        self.start_epoch = 1
        self.checkpoint_dir = config.save_dir

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])

        self.datasets = self._process_datasets(dataset_list)
        self.expert_model_dump_by_dataset = self._group_models_by_dataset()

        self.log_step = int(np.sqrt(self.config['dataset1_train_loader/args/batch_size'] or 16))

        metric_names = get_label_classification_report()
        print('USE ONLY', *metric_names)

        m = [f'train_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']

        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]
        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def _process_datasets(self, dataset_list):
        return [pd.concat((a.dataset.data, b.dataset.data), axis=0)
                          for a,b in dataset_list]

    def _group_models_by_dataset(self):
        num_dataset = len(self.datasets)
        groups = {chr(ord('A') + i): [] for i in range(num_dataset)}
        for model in self.expert_model_dump:
            model_label = re.findall(r'model-([A-Z_]+).pth', model.name)[0]

            for k, v in groups.items():
                if k not in model_label:
                    classifier = TextClassifierModel(self.text_embedding_size)
                    classifier.load_state_dict(torch.load(model))
                    v.append(classifier)
                    # v.append(model)

        return groups

    def train(self):
        self.training_step = 0
        batch_sizes = [self.config['dataset1_train_loader/args/batch_size'] or 16,
                       self.config['dataset2_train_loader/args/batch_size'] or 16,
                       self.config['dataset3_train_loader/args/batch_size'] or 16,
                       self.config['dataset4_train_loader/args/batch_size'] or 16,
                       self.config['dataset5_train_loader/args/batch_size'] or 16]

        batch_sizes = [32] * len(batch_sizes)

        loss_function = MoELoss(
            lambda_l1_gate=self.config['loss/lambda_l1_gate'],
            lambda_l1_exp=0,
            lambda_balancing=self.config['loss/lambda_balancing'],
            class_weights=self.config['loss/class_weights'])

        num_workers = self.config['dataset1_train_loader/args/num_workers']

        for i, test_dataset in enumerate(self.datasets):
            train_dataset = [x for j, x in enumerate(self.datasets) if i != j]
            train_dataset = TextDataset(pd.concat(train_dataset, axis=0))
            test_dataset = TextDataset(pd.concat(test_dataset, axis=0))

            # train_data_loader = DataLoader(train_dataset, batch_size=batch_sizes[i],
            #                                shuffle=True, num_workers=num_workers)
            # test_data_loader = DataLoader(test_dataset, batch_size=batch_sizes[i],
            #                                shuffle=False, num_workers=num_workers)

            train_data_loader = create_fast_dataloader_from_dataset(train_dataset,
                                                                    batch_size=batch_sizes[i],
                                                                    shuffle=True)

            test_data_loader = create_fast_dataloader_from_dataset(test_dataset,
                                                                   batch_size=batch_sizes[i],
                                                                   shuffle=False)

            self.train_on_dataset(train_data_loader, test_data_loader,
                                  loss_function, log_prefix=chr(ord('A') + i))

        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def train_on_dataset(self, train_loader, val_loader, loss_function, log_prefix='A'):
        best_loss = np.inf

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network = MoE(
                      self.text_embedding_size,
                      self.expert_model_dump_by_dataset[log_prefix],
                      trainable_expert=self.config['trainable_expert'],
                      use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, network)

                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            val_loss = self.evaluate(loss_function, network, val_loader,
                                     log_prefix=log_prefix, epoch_id=epoch)
            if val_loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = val_loss

        self.logger.info('Training process has finished.')

    def evaluate(self, loss_function, network, loader, log_prefix='A', epoch_id=0):
        current_loss = 0.
        network.eval()

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, network, validation=True)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                [self.valid_metrics.update(f'valid_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                current_loss += loss.loss.item()

                output = moe_outputs.weighted_outputs

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        # save results to file
        desc_dict = {
            'DATASET': log_prefix,
            'run_name': self.config['name'],
            'run_id': self.config.save_dir.name,
            'epoch': epoch_id
        }
        output_file = self.config.save_dir / 'results.xlsx'
        report = classification_report(output=all_outputs, target=all_targets)
        save_results_to_file(output_file, dict(report), desc_dict)

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)


class TrainerCrossDomainWithModelMerging:
    """
        Trainer class for cross-domain moe architecture with merging of the base model (by domain)
        """

    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) > 0
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        dir_path = Path(self.config['expert_model_dump_dir'])
        self.expert_model_dump = [dir_path / x for x in self.config['expert_model_dump']]
        self.start_epoch = 1
        self.checkpoint_dir = config.save_dir
        self.use_mapper = self.config['use_mapper']
        self.model_group_type = self.config['model_group_type']
        self.use_ties_merging = self.config['use_ties_merging']

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])

        self.datasets = dataset_list

        if self.model_group_type == 'by_datasets':
            self.expert_model_dump_by_dataset = self._group_models_by_dataset()
        else:
            self.expert_model_dump_by_dataset = self._group_models_by_models()

        self.mapper_model_dump = self.config['mapper_model_dump']

        self.log_step = int(np.sqrt(self.config['dataset1_train_loader/args/batch_size'] or 16))

        metric_names = get_label_classification_report()
        print('USE ONLY', *metric_names)

        m = [f'train_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']

        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]
        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def _group_models_by_dataset(self):
        num_dataset = len(self.datasets)
        groups = {chr(ord('A') + i): [] for i in range(num_dataset)}
        for model in self.expert_model_dump:
            model_label = re.findall(r'model-([A-Z_]+).pth', model.name)[0]
            model_label = model_label.split('_')
            if len(model_label) == 1:
                groups[model_label[0]].append(model)
            else:
                groups[model_label[1]].append(model)

        return groups

    def compute_class_weights(self, j_train_dataset_df):
        y = j_train_dataset_df['label']
        # class_counts = j_train_dataset_df['label'].value_counts()
        # class_weights = [1.0 / count for label, count in sorted(class_counts.items())]
        class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y), y=y).tolist()

        self.logger.info(f'class_weights: {class_weights}')
        return class_weights

    def _group_models_by_models(self):
        num_dataset = len(self.datasets)
        groups = {chr(ord('A') + i): [] for i in range(num_dataset)}
        for model in self.expert_model_dump:
            model_label = re.findall(r'model-([A-Z_]+).pth', model.name)[0]
            groups[model_label[0]].append(model)

        return groups

    def _compute_new_weights(self, weights):
        new_weights = []
        n_neurons = weights[0].shape[0]
        n_models = len(weights)

        for row in range(n_neurons):
            dist = np.zeros((n_models, n_models))

            for i in range(n_models):
                vec_i = weights[i][row]

                for j in range(i+1, n_models):
                    vec_j = weights[j][row]

                    tau = (vec_i - vec_j).abs().sum()
                    dist[i, j] = tau
                    dist[j, i] = tau

            v_sum = dist.sum(axis=0)
            _idx_model = v_sum.argmin()
            new_weights.append(weights[_idx_model][row])

        return torch.stack(new_weights)

    def load_model(self, f_name, p_dims):
        model = SimpleAEMapper(p_dims)
        model.load_state_dict(torch.load(f_name))
        model.eval()

        for p in model.parameters():
            p.requires_grad = False

        return model

    def _merge_models(self, models_name):
        init_models = []
        for i in range(len(models_name)):
            if self.use_mapper:
                init_models.append(models_name[i].state_dict())
            else:
                init_models.append(torch.load(models_name[i]))

        new_model_weights = {}
        parameters = list(init_models[0].keys())

        for name in parameters:
            weights = [m[name] for m in init_models]
            new_model_weights[name] = self._compute_new_weights(weights)

        new_model = TextClassifierModel(self.text_embedding_size)
        new_model.load_state_dict(new_model_weights)
        new_model.eval()
        return new_model

    def train(self):
        self.training_step = 0
        self.mapper = None

        batch_sizes = [32] * len(self.datasets)

        for i, (_, _, test_loader, dataset_name) in enumerate(self.datasets):
            target_label = chr(ord('A') + i)

            train_dataset = [adapt_x.dataset.data for j, (_, adapt_x, _, _) in enumerate(self.datasets) if i != j]
            train_dataset = pd.concat(train_dataset, axis=0)
            class_weights = self.compute_class_weights(train_dataset)

            if self.use_mapper:
                mapper_path = [path for path in self.mapper_model_dump if dataset_name.lower() in path][0]
                self.mapper = self.load_model(mapper_path, p_dims=[self.text_embedding_size, self.text_embedding_size])
                train_dataset = TextDatasetWithMapper(train_dataset, self.mapper)
                test_dataset = TextDatasetWithMapper(test_loader.dataset.data, self.mapper)
                test_loader = DataLoader(test_dataset,
                                         batch_size=self.config[f'dataset{i+1}_loader/args/batch_size'])
            else:
                train_dataset = TextDataset(train_dataset)
            train_data_loader = create_fast_dataloader_from_dataset(train_dataset,
                                                                    batch_size=batch_sizes[i],
                                                                    shuffle=True)

            self.expert_model = []
            for j, key in enumerate(self.expert_model_dump_by_dataset.keys()):
                if key != target_label:
                    m = [path for path in self.expert_model_dump_by_dataset[key] if target_label not in path.name]

                    if self.use_mapper:
                        tmp_m = []
                        for initial_classifier in m:
                            model_label = ''.join(
                                re.findall(r'model-([A-Z]+).pth|[A-Z]_([A-Z]+).pth', initial_classifier.name)[0])

                            classifier = TextClassifierModel(self.text_embedding_size).to(self.device)
                            classifier.load_state_dict(torch.load(initial_classifier))

                            k = ord(model_label.upper()) - ord('A')
                            _, adapt_k_loader, _, _ = self.datasets[k]
                            adapt_k_loader = DataLoader(TextDatasetWithMapper(adapt_k_loader.dataset.data, self.mapper),
                                                        batch_size=batch_sizes[k])
                            self.logger.info(f'Fine tuning model about dataset {model_label}')
                            new_classifier = self.train_classifier(adapt_k_loader, classifier,
                                                                   log_prefix=model_label + f'_adapt_with_mapper_{target_label}')
                            tmp_m.append(new_classifier)

                        m = tmp_m.copy()

                    if self.use_ties_merging:
                        self.logger.info(f' Merge models: {key} using ties merging')
                        init_model = None
                        model_to_check = []
                        for initial_classifier in m:
                            model_label = \
                            re.findall(r'model-([A-Z]+).pth|model-[A-Z]_([A-Z]+).pth', initial_classifier.name)[0]

                            if model_label[0] != '':
                                init_model = torch.load(initial_classifier)
                            else:
                                model_to_check.append(torch.load(initial_classifier))

                        new_state_dict = get_models(init_model, model_to_check, K=35, merge_func="dis-mean", _lambda=1)

                        expert = TextClassifierModel(self.text_embedding_size)
                        expert.load_state_dict(new_state_dict)
                    else:
                        self.logger.info(f'Merge models: {key} using vector difference')
                        expert = self._merge_models(m)
                        # expert.to(self.device)
                        # self.evaluate_base_model(BinaryCrossEntropy(), expert, test_loader, log_prefix=target_label,
                        #                          model_prefix=key)

                        # self.logger.info(f'Expert model adapted: {key}')
                        # _, adapt_loader_key, _, _ = self.datasets[j]
                        # expert = self.adapt_base_classifier(train_data_loader, BinaryCrossEntropy(), expert, log_prefix=key)
                        # self.expert_model.append(expert)

                    expert.to(self.device)
                    self.evaluate_base_model(BinaryCrossEntropy(), expert, test_loader, log_prefix=target_label,
                                             model_prefix=key)
                    self.expert_model.append(expert)

            # Train MOE
            self.logger.info('Start train MOE phase')
            loss_function = MoELoss(
                lambda_l1_gate=self.config['loss/lambda_l1_gate'],
                lambda_l1_exp=0,
                lambda_balancing=self.config['loss/lambda_balancing'],
                class_weights=class_weights)
            network = self.train_on_dataset(train_data_loader, None, loss_function, log_prefix=target_label)

            self.logger.info('start test phase')
            self.evaluate(loss_function, network, test_loader, log_prefix=target_label)


        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def train_classifier(self, trainloader, network, num_epochs=10, log_prefix='A'):
        best_loss = np.inf
        best_weights = None

        bceloss = BinaryCrossEntropy()
        l1loss = L1LossBetweenModels()

        original_classifier = copy.deepcopy(network)

        filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
        len_epoch = len(trainloader)

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = [0]
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(trainloader):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                y_pred = network(inputs)
                loss = bceloss(y_pred, targets) + l1loss(network, original_classifier)
                loss.backward()
                optimizer.step()

                current_loss[0] += loss.item()

                self.writer.set_step(self.training_step)
                self.training_step += 1
                self.train_metrics.update(f'train_{log_prefix}/loss', loss.item())
                batch_number += 1

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss[0] / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            loss_batch = current_loss[0] / batch_number
            if loss_batch < best_loss:
                best_loss = loss_batch
                best_weights = network.state_dict()

        self.logger.info('Training process has finished.')

        network.load_state_dict(best_weights)
        return network

    def adapt_base_classifier(self, trainloader, loss_function, network, num_epochs=10, log_prefix='A'):
        best_loss = np.inf
        best_network_weights = None

        filename = str(self.checkpoint_dir / f'checkpoint-merge-model-adapt-{log_prefix}.pth')
        len_epoch = len(trainloader)

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = [0]
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(trainloader):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                logit = network(inputs)
                # loss = loss_function(F.sigmoid(logit), targets)
                loss = loss_function(logit, targets)
                loss.backward()
                optimizer.step()

                current_loss[0] += loss.item()

                self.writer.set_step(self.training_step)
                self.training_step += 1
                self.train_metrics.update(f'adapt_{log_prefix}/loss', loss.item())
                batch_number += 1

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'adapt_{log_prefix}/loss_epoch',
                                      current_loss[0] / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            # val_loss = self.evaluate(loss_function, network, valloader, log_prefix=log_prefix)
            loss_batch = current_loss[0] / batch_number
            if loss_batch < best_loss:
                best_loss = loss_batch
                save_model(network, filename)
                best_network_weights = network.state_dict()

        self.logger.info('Training process has finished.')

        network.load_state_dict(best_network_weights)
        return network

    def train_on_dataset(self, train_loader, valloader, loss_function, log_prefix='A'):
        best_loss = np.inf
        best_network_weights = None

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network = MoE(
                      self.text_embedding_size,
                      self.expert_model,
                      trainable_expert=self.config['trainable_expert'],
                      use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, network)

                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            loss = current_loss / batch_number

            if loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = loss
                best_network_weights = network.state_dict()

        self.logger.info('Training process has finished.')

        network.load_state_dict(best_network_weights)
        return network

    def evaluate(self, loss_function, network, loader, log_prefix='A', epoch_id=0):
        current_loss = 0.
        network.eval()

        n_expert = 4
        results_df = {k: [] for k in ['w_1', 'w_2', 'w_3', 'w_4', 'y_pred', 'label', 'e_1', 'e_2', 'e_3', 'e_4']}

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, network, validation=True)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                [self.valid_metrics.update(f'valid_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                current_loss += loss.loss.item()

                output = moe_outputs.weighted_outputs

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

                results_df['y_pred'].extend(output.detach().cpu().numpy().flatten())
                results_df['label'].extend(targets.cpu().numpy().astype(int))

                for exp in range(n_expert):
                    results_df[f'e_{exp+1}'].extend(moe_outputs.experts_outputs[:, exp, 0].detach().cpu().numpy())
                    results_df[f'w_{exp+1}'].extend(moe_outputs.gate_probs[:, exp].detach().cpu().numpy())

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            results_df = pd.DataFrame(results_df)
            results_df.to_excel(self.config.save_dir / f'predictions_{log_prefix}.xlsx', index=False)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        # save results to file
        desc_dict = {
            'DATASET': log_prefix,
            'run_name': self.config['name'],
            'run_id': self.config.save_dir.name,
            'epoch': epoch_id
        }
        output_file = self.config.save_dir / 'results.xlsx'
        report = classification_report(output=all_outputs, target=all_targets)
        save_results_to_file(output_file, dict(report), desc_dict)

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)

    def evaluate_base_model(self, loss_function, network, loader, log_prefix='A', model_prefix='A'):
        file_path = self.config.save_dir / f'pred_{log_prefix}_preMOE.xlsx'
        current_loss = 0.
        network.to(self.device)
        network.eval()

        with torch.no_grad():
            all_outputs = []
            all_targets = []
            all_scores = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                output = network(inputs)
                # loss = loss_function(F.sigmoid(logit), targets)
                loss = loss_function(output, targets)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                self.valid_metrics.update(f'valid_base_model_{log_prefix}/loss', loss.item())

                current_loss += loss.item()

                # output = F.sigmoid(logit)

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))
                all_scores.extend(output.detach().cpu().numpy())

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)
            all_scores = np.array(all_scores)

            if os.path.exists(file_path):
                df = pd.read_excel(file_path)
                # Add the new column
                df[f'labels_{model_prefix}'] = all_targets.flatten()
                df[f'scores_{model_prefix}'] = all_scores.flatten()
            else:
                # Create a new dataframe with the scores
                df = pd.DataFrame({f'labels_{model_prefix}': all_targets.flatten(),
                                   f'scores_{model_prefix}': all_scores.flatten()})

                # Save to Excel without index
            df.to_excel(file_path, index=False)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)


class TrainerCrossDomainWithMergingAndDomainSignal(TrainerCrossDomainWithModelMerging):
    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        super().__init__(metric_ftns, config, device,
                         dataset_list, **kwargs)
        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) > 0
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        dir_path = Path(self.config['expert_model_dump_dir'])
        if self.config['input_folder']:
            dir_path = Path(self.config['input_folder'])
        self.logger.info(f'Load models from directory: {dir_path}')
        self.expert_model_dump = [dir_path / x for x in self.config['expert_model_dump']]
        self.start_epoch = 1
        self.checkpoint_dir = config.save_dir
        self.model_group_type = self.config['model_group_type']
        self.pre_train_domain_classifier = self.config['pre_train_domain_classifier']

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])

        self.datasets = dataset_list

        if self.model_group_type == 'by_datasets':
            self.expert_model_dump_by_dataset = self._group_models_by_dataset()
        else:
            self.expert_model_dump_by_dataset = self._group_models_by_models()

        self.log_step = int(np.sqrt(self.config['batch_size'] or 16))

        metric_names = get_label_classification_report()
        print('USE ONLY', *metric_names)

        m = [f'train_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']

        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]
        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def train(self):
        self.training_step = 0

        # batch_sizes = [self.config['batch_size']] * len(self.datasets)
        batch_sizes = [64] * len(self.datasets)

        for i, (_, _, test_loader, dataset_name) in enumerate(self.datasets):
            SEED = int(self.config['seed'] or 42)
            set_reproducibility(SEED)

            target_label = chr(ord('A') + i)
            if target_label != os.environ['DATASET_LABEL']:
                continue

            train_dataset = [adapt_x.dataset.data for j, (_, adapt_x, _, _) in enumerate(self.datasets) if i != j]

            for j, df in enumerate(train_dataset):
                df['src'] = j

            train_dataset = pd.concat(train_dataset, axis=0)
            class_weights = self.compute_class_weights(train_dataset)

            train_dataset = TextDatasetWithSource(train_dataset)
            train_data_loader = create_fast_dataloader_from_dataset(train_dataset,
                                                                    batch_size=batch_sizes[i],
                                                                    shuffle=True)

            self.expert_model = []
            for j, key in enumerate(self.expert_model_dump_by_dataset.keys()):
                if key != target_label:
                    m = [path for path in self.expert_model_dump_by_dataset[key] if target_label not in path.name]

                    self.logger.info(f' Merge models: {key} using ties merging')
                    init_model = None
                    model_to_check = []
                    for initial_classifier in m:
                        model_label = re.findall(r'model-([A-Z]+).pth|model-[A-Z]_([A-Z]+).pth',
                                                 initial_classifier.name)[0]

                        if model_label[0] != '':
                            init_model = torch.load(initial_classifier)
                        else:
                            model_to_check.append(torch.load(initial_classifier))

                    new_state_dict = get_models(init_model, model_to_check, K=35, merge_func="dis-mean", _lambda=1)

                    expert = TextClassifierModel(self.text_embedding_size)
                    expert.load_state_dict(new_state_dict)
                    expert.to(self.device)
                    self.evaluate_base_model(BinaryCrossEntropy(), expert, test_loader, log_prefix=target_label,
                                             model_prefix=key)
                    self.expert_model.append(expert)

            # Train MOE
            self.logger.info('Start train MOE phase')
            loss_function = MoELossWithDomain(
                lambda_l1_gate=self.config['loss/lambda_l1_gate'],
                lambda_l1_exp=0,
                lambda_balancing=self.config['loss/lambda_balancing'],
                lambda_expert_loss=self.config['loss/lambda_expert_loss'],
                lambda_domain_loss=self.config['loss/lambda_domain_loss'],
                class_weights=class_weights)
            network = self.train_on_dataset(train_data_loader, None, loss_function, log_prefix=target_label)

            self.logger.info('start test phase')
            self.evaluate(loss_function, network, test_loader, log_prefix=target_label)

        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def train_on_dataset(self, train_loader, val_loader, loss_function, log_prefix='A'):
        best_loss = np.inf
        best_network_weights = None

        num_epochs = max(20, int(self.config['trainer/epochs'] // len(train_loader)))
        len_epoch = len(train_loader)
        self.logger.info(f'Dataset: {log_prefix} -> num_epochs: {num_epochs}')

        network = MoEWithDomainDetector(
            self.text_embedding_size,
            self.expert_model,
            domain_size=len(self.datasets) - 1,
            trainable_expert=self.config['trainable_expert'],
            use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)

        if self.pre_train_domain_classifier:
            self._pre_train_domain_detector(network, train_loader, log_prefix)

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets, srcs = data
                inputs, targets, srcs = (inputs.to(self.device),
                                         targets.to(self.device),
                                         srcs.long().to(self.device))

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, srcs, network)
                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            valid_loss = current_loss / batch_number

            if valid_loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = valid_loss
                best_network_weights = network.state_dict()

        self.logger.info('Training process has finished.')
        network.load_state_dict(best_network_weights)
        return network

    def _pre_train_domain_detector(self, network, train_loader, log_prefix):
        num_epochs = 20
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        loss_function = torch.nn.CrossEntropyLoss()
        len_epoch = len(train_loader)

        self.logger.info(f'Pre-Train domain detector for run {log_prefix}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, _, srcs = data
                inputs, srcs = inputs.to(self.device), srcs.long().to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs.domain_outputs, srcs)
                loss += .1 * torch.sum(.5 - torch.abs(.5 - moe_outputs.domain_outputs))
                loss.backward()
                optimizer.step()

                current_loss += loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                self.train_metrics.update(f'train_{log_prefix}/domain_pre_train_loss',
                                          loss.item())

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Domain - Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/domain_pre_train_loss_epoch',
                                      current_loss / batch_number)

        self.logger.info('Domain - Training process has finished.')

    def evaluate(self, loss_function, network, loader, log_prefix='A', epoch_id=0):
        current_loss = 0.
        network.eval()

        n_expert = 4
        results_df = {k: [] for k in ['w_1', 'w_2', 'w_3', 'w_4', 'y_pred', 'label', 'e_1', 'e_2', 'e_3', 'e_4']}

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, None, network, validation=True)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                [self.valid_metrics.update(f'valid_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                current_loss += loss.loss.item()

                output = moe_outputs.weighted_outputs

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

                results_df['y_pred'].extend(output.detach().cpu().numpy().flatten())
                results_df['label'].extend(targets.cpu().numpy().astype(int))

                for exp in range(n_expert):
                    results_df[f'e_{exp + 1}'].extend(moe_outputs.experts_outputs[:, exp, 0].detach().cpu().numpy())
                    results_df[f'w_{exp + 1}'].extend(moe_outputs.gate_probs[:, exp].detach().cpu().numpy())

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            results_df = pd.DataFrame(results_df)
            results_df.to_excel(self.config.save_dir / f'predictions_{log_prefix}.xlsx', index=False)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        # save results to file
        desc_dict = {
            'DATASET': log_prefix,
            'run_name': self.config['name'],
            'run_id': self.config.save_dir.name,
            'epoch': epoch_id
        }
        output_file = self.config.save_dir / 'results.xlsx'
        report = classification_report(output=all_outputs, target=all_targets)
        save_results_to_file(output_file, dict(report), desc_dict)

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)

class TrainerCrossDomainWithMergingAndDomainSignalForAdaptation:
    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) > 0
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']

        self.start_epoch = 1
        self.checkpoint_dir = config.save_dir

        self.mode_model = Path(self.config['moe_model_dump'])

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])

        self.datasets = dataset_list

        self.log_step = int(np.sqrt(self.config['batch_size'] or 16))

        metric_names = get_label_classification_report()
        print('USE ONLY', *metric_names)

        m = [f'train_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']

        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]
        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def compute_class_weights(self, j_train_dataset_df):
        y = j_train_dataset_df['label']
        # class_counts = j_train_dataset_df['label'].value_counts()
        # class_weights = [1.0 / count for label, count in sorted(class_counts.items())]
        class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y), y=y).tolist()

        self.logger.info(f'class_weights: {class_weights}')
        return class_weights

    def _partition_indexes_impl(self, df, rnd):
        budget_adaptations = [x // 2 for x in self.config['budget_adaptation']]

        indexes = list(range(len(df)))
        rnd.shuffle(indexes)
        partitions = []

        for size in budget_adaptations:
            partitions.append(indexes[0:size])

        return partitions

    def partition_indexes(self, real_dataset, fake_dataset):
        SEED = int(self.config['seed'] or 42)
        rnd = np.random.RandomState(SEED)
        a = self._partition_indexes_impl(real_dataset, rnd)
        b = self._partition_indexes_impl(fake_dataset, rnd)
        return a, b

    def create_adapt_dataset(self, real_dataset, fake_dataset, idx_adapt_real, idx_adapt_fake):
        batch_size = min(32, len(idx_adapt_real) + len(idx_adapt_fake))

        df_adapt = pd.concat((real_dataset.iloc[idx_adapt_real],
                              fake_dataset.iloc[idx_adapt_fake]), ignore_index=True)

        adapt_dataloader = DataLoader(TextDataset(df_adapt), batch_size=batch_size, shuffle=True)

        class_weights = self.compute_class_weights(df_adapt)

        return adapt_dataloader, class_weights


    def train(self):
        self.training_step = 0

        _, adapt_testloader, test_loader, dataset_name = self.datasets[0]

        df = adapt_testloader.dataset.data
        real_dataset = df[df['label'] == 0].reset_index(drop=True)
        fake_dataset = df[df['label'] == 1].reset_index(drop=True)

        partition_idx_real, partition_idx_fake = self.partition_indexes(real_dataset, fake_dataset)

        for idx1, idx2 in zip(partition_idx_real, partition_idx_fake):
            SEED = int(self.config['seed'] or 42)
            set_reproducibility(SEED)
            budget_adaptation = len(idx1) + len(idx2)

            adapt_dataloader, class_weights = self.create_adapt_dataset(real_dataset, fake_dataset, idx1, idx2)

            # Train MOE
            self.logger.info(f'Start train MOE phase with {budget_adaptation=}')
            loss_function = MoELossWithDomain(
                lambda_l1_gate=self.config['loss/lambda_l1_gate'],
                lambda_l1_exp=0,
                lambda_balancing=self.config['loss/lambda_balancing'],
                lambda_expert_loss=self.config['loss/lambda_expert_loss'],
                lambda_domain_loss=0,
                class_weights=class_weights)

            self.expert_model = []
            for n_expert in range(self.config['num_experts']):
                expert = TextClassifierModel(self.text_embedding_size)
                expert.to(self.device)
                self.expert_model.append(expert)

            network = MoEWithDomainDetector(
                self.text_embedding_size,
                self.expert_model,
                domain_size=self.config['num_experts'],
                trainable_expert=self.config['trainable_expert'],
                use_hard_prediction=self.config['use_hard_prediction'])
            network.load_state_dict(torch.load(self.mode_model))
            network.to(self.device)

            network = self.adapt_on_dataset(adapt_dataloader, None, loss_function, network,
                                            log_prefix=dataset_name + '_budget_' + str(budget_adaptation))

            self.logger.info('start test phase')
            self.evaluate(loss_function, network, test_loader, log_prefix=dataset_name + '_budget_' + str(budget_adaptation))

        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def adapt_on_dataset(self, train_loader, val_loader, loss_function, network, log_prefix='A'):
        best_loss = np.inf
        best_network_weights = None

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)
        self.logger.info(f'Dataset: {log_prefix} -> num_epochs: {num_epochs}')

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            current_loss_bce = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets = data
                inputs, targets = (inputs.to(self.device), targets.to(self.device))

                srcs = torch.zeros_like(targets)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, srcs, network) #, original_net=original_moe.gate, new_net=network.gate)
                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()
                current_loss_bce += loss.bce_loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            valid_loss = current_loss_bce / batch_number

            if valid_loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-adapted-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = valid_loss
                best_network_weights = network.state_dict()

        self.logger.info('Training process has finished.')
        # network.load_state_dict(best_network_weights)
        return network


    def evaluate(self, loss_function, network, loader, log_prefix='A', epoch_id=0):
        current_loss = 0.
        network.eval()

        n_expert = 4
        results_df = {k: [] for k in ['w_1', 'w_2', 'w_3', 'w_4', 'y_pred', 'label', 'e_1', 'e_2', 'e_3', 'e_4']}

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, None, network, validation=True)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                [self.valid_metrics.update(f'valid_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                current_loss += loss.loss.item()

                output = moe_outputs.weighted_outputs

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

                results_df['y_pred'].extend(output.detach().cpu().numpy().flatten())
                results_df['label'].extend(targets.cpu().numpy().astype(int))

                for exp in range(n_expert):
                    results_df[f'e_{exp + 1}'].extend(moe_outputs.experts_outputs[:, exp, 0].detach().cpu().numpy())
                    results_df[f'w_{exp + 1}'].extend(moe_outputs.gate_probs[:, exp].detach().cpu().numpy())

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            results_df = pd.DataFrame(results_df)
            results_df.to_excel(self.config.save_dir / f'predictions_{log_prefix}.xlsx', index=False)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        # save results to file
        desc_dict = {
            'DATASET': log_prefix,
            'run_name': self.config['name'],
            'run_id': self.config.save_dir.name,
            'epoch': epoch_id
        }
        output_file = self.config.save_dir / f'results_{log_prefix}.xlsx'
        report = classification_report(output=all_outputs, target=all_targets)
        save_results_to_file(output_file, dict(report), desc_dict)

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)

class TrainerCrossDomainHierarchicalMoe(TrainerCrossDomainMoe):
    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        super().__init__(metric_ftns, config, device,
                 dataset_list, **kwargs)

        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) > 0
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        dir_path = Path(self.config['expert_model_dump_dir'])
        self.expert_model_dump = [ dir_path / x for x in self.config['expert_model_dump']]
        self.start_epoch = 1
        self.checkpoint_dir = config.save_dir

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])

        self.datasets = self._process_datasets(dataset_list)
        self.dataset_list = dataset_list
        self.expert_model_dump_phase_A = self._group_models_by_dataset_phaseA()
        self.expert_model_dump_phase_B = []

        self.log_step = int(np.sqrt(self.config['dataset1_train_loader/args/batch_size'] or 16))

        metric_names = get_label_classification_report()
        print('USE ONLY', *metric_names)

        m = [f'train_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']

        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]
        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def _group_models_by_dataset_phaseA(self):
        num_dataset = len(self.datasets)
        groups = {chr(ord('A') + i): [] for i in range(num_dataset)}
        for model in self.expert_model_dump:
            model_label = re.findall(r'model-([A-Z_]+).pth', model.name)[0]
            groups[model_label[0]].append(model)

        return groups

    def _group_models_by_dataset_phaseB(self, expert_model_dump):
        num_dataset = len(self.datasets)
        groups = {chr(ord('A') + i): [] for i in range(num_dataset)}

        for k, _ in groups.items():
            groups[k] = expert_model_dump

        return groups

    def train(self):
        self.training_step = 0
        batch_sizes = [self.config['dataset1_train_loader/args/batch_size'] or 16,
                       self.config['dataset2_train_loader/args/batch_size'] or 16,
                       self.config['dataset3_train_loader/args/batch_size'] or 16,
                       self.config['dataset4_train_loader/args/batch_size'] or 16,
                       self.config['dataset5_train_loader/args/batch_size'] or 16]

        batch_sizes = [32] * len(batch_sizes)

        loss_function = MoELoss(
            lambda_l1_gate=self.config['loss/lambda_l1_gate'],
            lambda_l1_exp=0,
            lambda_balancing=self.config['loss/lambda_balancing'],
            class_weights=self.config['loss/class_weights'])

        num_workers = self.config['dataset1_train_loader/args/num_workers']

        # PHASE A
        for i, _ in enumerate(self.datasets):
            _, train_data_loader = self.dataset_list[i]

            model = self.train_on_dataset_phase_A(train_data_loader,
                                  loss_function, log_prefix=chr(ord('A') + i))

            self.expert_model_dump_phase_B.append(model)

        self.expert_model_dump_phase_B = self._group_models_by_dataset_phaseB(self.expert_model_dump_phase_B)

        # PHASE B
        for i, test_dataset in enumerate(self.datasets):
            train_dataset = [x for j, x in enumerate(self.datasets) if i != j]
            train_dataset = TextDataset(pd.concat(train_dataset, axis=0))
            test_dataset = TextDataset(pd.concat(test_dataset, axis=0))

            train_data_loader = create_fast_dataloader_from_dataset(train_dataset,
                                                                    batch_size=batch_sizes[i],
                                                                    shuffle=True)

            test_data_loader = create_fast_dataloader_from_dataset(test_dataset,
                                                                   batch_size=batch_sizes[i],
                                                                   shuffle=False)

            self.train_on_dataset_phase_B(train_data_loader, test_data_loader,
                                  loss_function, log_prefix=chr(ord('A') + i))



        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def train_on_dataset_phase_A(self, train_loader, loss_function, log_prefix='A'):
        best_loss = np.inf

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network = MoE(
            self.text_embedding_size,
            self.expert_model_dump_phase_A[log_prefix],
            trainable_expert=self.config['trainable_expert'],
            use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, network)

                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_phase_A_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_phase_A_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_phase_A_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            current_loss = current_loss / batch_number

            if current_loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-phase-A-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = current_loss

        self.logger.info('Training process has finished.')

        if Path(filename).exists():
            best_model = network.set_state_dict(torch.load(filename)).to(self.device)
        else:
            best_model = network

        return best_model

    def train_on_dataset_phase_B(self, train_loader, val_loader, loss_function, log_prefix='A'):
        filename = str(self.checkpoint_dir / f'checkpoint-phase-B-model-{log_prefix}.pth')
        best_loss = np.inf

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network = MoE(
            self.text_embedding_size,
            self.expert_model_dump_phase_B[log_prefix],
            trainable_expert=self.config['trainable_expert'],
            use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, network)

                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_phase_B_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_phase_B_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_phase_B_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            val_loss = self.evaluate(loss_function, network, val_loader,
                                     log_prefix=log_prefix, epoch_id=epoch)
            if val_loss < best_loss:
                save_model(network, filename)
                best_loss = val_loss

        self.logger.info('Training process has finished.')

        if Path(filename).exists():
            best_model = network.set_state_dict(torch.load(filename)).to(self.device)
        else:
            best_model = network

        return best_model


class TrainerCrossDomainMoeMaxProbability(TrainerCrossDomainMoe):
    def train(self):
        self.training_step = 0
        batch_sizes = [self.config['dataset1_train_loader/args/batch_size'] or 16,
                       self.config['dataset2_train_loader/args/batch_size'] or 16,
                       self.config['dataset3_train_loader/args/batch_size'] or 16,
                       self.config['dataset4_train_loader/args/batch_size'] or 16,
                       self.config['dataset5_train_loader/args/batch_size'] or 16]

        loss_function = MoEBCELoss(class_weights=self.config['loss/class_weights'])

        num_workers = self.config['dataset1_train_loader/args/num_workers']

        for i, test_dataset in enumerate(self.datasets):
            # train_dataset = [x for j, x in enumerate(self.datasets) if i != j]
            # train_dataset = TextDataset(pd.concat(train_dataset, axis=0))

            test_dataset = TextDataset(test_dataset)

            # train_data_loader = DataLoader(train_dataset, batch_size=batch_sizes[i],
            #                                shuffle=True, num_workers=num_workers)
            # test_data_loader = DataLoader(test_dataset, batch_size=batch_sizes[i],
            #                                shuffle=False, num_workers=num_workers)

            test_data_loader = create_fast_dataloader_from_dataset(test_dataset,
                                                                   batch_size=batch_sizes[i],
                                                                   shuffle=False)

            log_prefix = chr(ord('A') + i)

            network = MaxProbabilityModel(self.text_embedding_size,
                          self.expert_model_dump_by_dataset[log_prefix])
            network.to(self.device)

            self.evaluate(loss_function, network, test_data_loader,
                          log_prefix=log_prefix, epoch_id=0)


class TrainerCrossDomainStacking(TrainerCrossDomainMoe):
    def train(self):
        self.training_step = 0
        batch_sizes = [self.config['dataset1_train_loader/args/batch_size'] or 16,
                       self.config['dataset2_train_loader/args/batch_size'] or 16,
                       self.config['dataset3_train_loader/args/batch_size'] or 16,
                       self.config['dataset4_train_loader/args/batch_size'] or 16,
                       self.config['dataset5_train_loader/args/batch_size'] or 16]

        loss_function = MoEBCELoss(class_weights=self.config['loss/class_weights'])

        num_workers = self.config['dataset1_train_loader/args/num_workers']

        for i, test_dataset in enumerate(self.datasets):
            train_dataset = [x for j, x in enumerate(self.datasets) if i != j]
            train_dataset = TextDataset(pd.concat(train_dataset, axis=0))

            test_dataset = TextDataset(test_dataset)

            train_data_loader = DataLoader(train_dataset, batch_size=batch_sizes[i],
                                           shuffle=True, num_workers=num_workers)
            test_data_loader = DataLoader(test_dataset, batch_size=batch_sizes[i],
                                           shuffle=False, num_workers=num_workers)

            self.train_on_dataset(train_data_loader, test_data_loader,
                                  loss_function, log_prefix=chr(ord('A') + i))

    def train_on_dataset(self, train_loader, val_loader, loss_function, log_prefix='A'):
        best_loss = np.inf

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network = MoE(self.text_embedding_size,
                      self.expert_model_dump_by_dataset[log_prefix],
                      use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, network)
                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            val_loss = self.evaluate(loss_function, network, val_loader,
                                     log_prefix=log_prefix, epoch_id=epoch)
            if val_loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = val_loss

        self.logger.info('Training process has finished.')


class TrainerCrossDomainSparseMoE(TrainerCrossDomainMoe):
    def train(self):
        self.training_step = 0
        batch_sizes = [self.config['dataset1_train_loader/args/batch_size'] or 16,
                       self.config['dataset2_train_loader/args/batch_size'] or 16,
                       self.config['dataset3_train_loader/args/batch_size'] or 16,
                       self.config['dataset4_train_loader/args/batch_size'] or 16,
                       self.config['dataset5_train_loader/args/batch_size'] or 16]

        loss_function = MoEBCELoss(class_weights=self.config['loss/class_weights'])

        num_workers = self.config['dataset1_train_loader/args/num_workers']

        for i, test_dataset in enumerate(self.datasets):
            train_dataset = [x for j, x in enumerate(self.datasets) if i != j]
            train_dataset = TextDataset(pd.concat(train_dataset, axis=0))

            test_dataset = TextDataset(test_dataset)

            train_data_loader = DataLoader(train_dataset, batch_size=batch_sizes[i],
                                           shuffle=True, num_workers=num_workers)
            test_data_loader = DataLoader(test_dataset, batch_size=batch_sizes[i],
                                           shuffle=False, num_workers=num_workers)

            self.train_on_dataset(train_data_loader, test_data_loader,
                                  loss_function, log_prefix=chr(ord('A') + i))

    def train_on_dataset(self, train_loader, val_loader, loss_function, log_prefix='A'):
        best_loss = np.inf

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network = MoESparseModel(self.text_embedding_size,
                                 self.expert_model_dump_by_dataset[log_prefix],
                                 use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss_container = loss_function(moe_outputs, targets, network)
                loss = loss_container.loss + moe_outputs.loss
                loss.backward()
                optimizer.step()

                current_loss += loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss_container._asdict().items() if metric_name != 'loss']
                self.train_metrics.update(f'train_{log_prefix}/loss', loss.item())

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            val_loss = self.evaluate(loss_function, network, val_loader,
                                     log_prefix=log_prefix, epoch_id=epoch)
            if val_loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = val_loss

        self.logger.info('Training process has finished.')


class TrainerCrossDomainMoeWithDomainSignal(TrainerCrossDomainMoe):
    def _process_datasets(self, dataset_list):
        return dataset_list

    def train(self):
        self.training_step = 0

        batch_sizes = [32] * len(self.datasets)

        loss_function = MoELossWithDomain(
            lambda_l1_gate=self.config['loss/lambda_l1_gate'],
            lambda_l1_exp=0,
            lambda_balancing=self.config['loss/lambda_balancing'],
            class_weights=self.config['loss/class_weights'])

        for i, (_, _, test_data_loader, dataset_name) in enumerate(self.datasets):
            train_dataset = [adapt_x.dataset.data for j, (_, adapt_x, _, _) in enumerate(self.datasets) if i != j]

            for j, df in enumerate(train_dataset):
                df['src'] = j

            train_dataset = pd.concat(train_dataset, axis=0)

            train_dataset = TextDatasetWithSource(train_dataset)
            train_data_loader = create_fast_dataloader_from_dataset(train_dataset,
                                                                    batch_size=batch_sizes[i],
                                                                    shuffle=True)

            network = self.train_on_dataset(train_data_loader, None, loss_function,
                                            log_prefix=chr(ord('A') + i))
            self.logger.info('start test phase')
            self.evaluate(loss_function, network, test_data_loader, log_prefix=chr(ord('A') + i))


        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def train_on_dataset(self, train_loader, val_loader, loss_function, log_prefix='A'):
        best_loss = np.inf
        best_network_weights = None

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network = MoEWithDomainDetector(
                      self.text_embedding_size,
                      self.expert_model_dump_by_dataset[log_prefix],
                      domain_size=len(self.datasets) - 1,
                      trainable_expert=self.config['trainable_expert'],
                      use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)

        self._pre_train_domain_detector(network, train_loader, log_prefix)

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets, srcs = data
                inputs, targets, srcs = (inputs.to(self.device),
                                         targets.to(self.device),
                                         srcs.long().to(self.device))

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, srcs, network)
                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            loss = current_loss / batch_number
            if loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = loss
                best_network_weights = network.state_dict()

        self.logger.info('Training process has finished.')
        network.load_state_dict(best_network_weights)

        return network

    def evaluate(self, loss_function, network, loader, log_prefix='A', epoch_id=0):
        current_loss = 0.
        network.eval()

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, None, network, validation=True)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                [self.valid_metrics.update(f'valid_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                current_loss += loss.loss.item()

                output = moe_outputs.weighted_outputs

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        # save results to file
        desc_dict = {
            'DATASET': log_prefix,
            'run_name': self.config['name'],
            'run_id': self.config.save_dir.name,
            'epoch': epoch_id
        }
        output_file = self.config.save_dir / 'results.xlsx'
        report = classification_report(output=all_outputs, target=all_targets)
        save_results_to_file(output_file, dict(report), desc_dict)

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)

    def _pre_train_domain_detector(self, network, train_loader, log_prefix):
        num_epochs = 20
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        loss_function = torch.nn.CrossEntropyLoss()
        len_epoch = len(train_loader)

        self.logger.info(f'Pre-Train domain detector for run {log_prefix}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, _, srcs = data
                inputs, srcs = inputs.to(self.device), srcs.long().to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs.domain_outputs, srcs)
                loss += .1 * torch.sum(.5 - torch.abs(.5 - moe_outputs.domain_outputs))
                loss.backward()
                optimizer.step()

                current_loss += loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                self.train_metrics.update(f'train_{log_prefix}/domain_pre_train_loss',
                                          loss.item())

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Domain - Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/domain_pre_train_loss_epoch',
                                      current_loss / batch_number)

        self.logger.info('Domain - Training process has finished.')


class TrainerCrossDomainMoeWithModelSelection(TrainerCrossDomainMoe):
    """
    Implement a model selection strategy to use only the BEST models in the MoE.
    It is a pre-train stage where all models are filtered by a criteria evaluated on
    the training set
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.logger.info('Init model selection')
        for i in range(len(self.datasets)):
            dataset_label = chr(ord('A') + i)

            self.logger.info(f'Process dataset: {dataset_label}')
            results = {}

            for j, (_, adapt_loader, _, dataset_name) in enumerate(self.datasets):
                if j == i: continue
                partition_label = chr(ord('A') + j)

                train_dataset = TextDataset(adapt_loader.dataset.data)
                train_data_loader = create_fast_dataloader_from_dataset(train_dataset,
                                                                        batch_size=100,
                                                                        shuffle=False)

                all_results = []
                for model in self.expert_model_dump_by_dataset[dataset_label]:
                    model_label = re.findall(r'model-([A-Z_]+).pth', model.name)[0]
                    if '_' not in model_label:
                        continue

                    metric_result = self._do_model_selection(model, train_data_loader)
                    all_results.append((metric_result, model))

                    if partition_label in results:
                        results[partition_label].append((metric_result, model))
                    else:
                        results[partition_label] = [(metric_result, model)]

                all_results.sort(reverse=True)

                self.logger.info(f'BEST models on {partition_label} for TEST {dataset_label}:')
                for r, f in all_results:
                    self.logger.info(f'{r:.4f}\t{f.name}')

            self.logger.info(f'SELECTED models for TEST {dataset_label}:')
            for model_list in results.values():
                model_list.sort(reverse=True)
                while len(model_list) > 2:
                    del model_list[-1]
                for r, f in model_list:
                    self.logger.info(f'{r:.4f}\t{f.name}')

            expert_tmp =[]
            for model_list in results.values():
                for x in model_list:
                    exp = TextClassifierModel(self.text_embedding_size)
                    exp.load_state_dict(torch.load(x[1]))
                    expert_tmp.append(exp)

            self.expert_model_dump_by_dataset[dataset_label] = expert_tmp

        self.logger.info('init model selection DONE')

    def _process_datasets(self, dataset_list):
        return dataset_list

    def _do_model_selection(self, model_fname, test_data_loader):

        network = TextClassifierModel(self.text_embedding_size)
        network.load_state_dict(torch.load(model_fname))
        network.eval()

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for inputs, targets in tqdm(test_data_loader):
                y = network(inputs)

                all_outputs.extend((y.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            report = classification_report_sklearn(all_targets,
                                                   all_outputs,
                                                   target_names=['real', 'fake'],
                                                   output_dict=True)

            return report['macro avg']['f1-score']

    def train(self):
        self.training_step = 0
        batch_sizes = [32] * len(self.datasets)

        loss_function = MoELossWithDomain(
            lambda_l1_gate=self.config['loss/lambda_l1_gate'],
            lambda_l1_exp=0,
            lambda_balancing=self.config['loss/lambda_balancing'],
            class_weights=self.config['loss/class_weights'])

        for i, (_, _, test_loader, dataset_name) in enumerate(self.datasets):
            train_dataset = [adapt_x.dataset.data for j, (_, adapt_x, _, _) in enumerate(self.datasets) if i != j]

            for j, df in enumerate(train_dataset):
                df['src'] = j

            train_dataset = pd.concat(train_dataset, axis=0)

            train_dataset = TextDatasetWithSource(train_dataset)
            train_data_loader = create_fast_dataloader_from_dataset(train_dataset,
                                                                    batch_size=batch_sizes[i],
                                                                    shuffle=True)

            network = self.train_on_dataset(train_data_loader, None,
                                  loss_function, log_prefix=chr(ord('A') + i))

            self.logger.info('start test phase')
            self.evaluate(loss_function, network, test_loader, log_prefix=chr(ord('A') + i))

        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def train_on_dataset(self, train_loader, val_loader, loss_function, log_prefix='A'):
        best_loss = np.inf
        best_network_weights = None

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network = MoEWithDomainDetector(
                      self.text_embedding_size,
                      self.expert_model_dump_by_dataset[log_prefix],
                      domain_size=len(self.datasets) - 1,
                      trainable_expert=self.config['trainable_expert'],
                      use_hard_prediction=self.config['use_hard_prediction'])
        network.to(self.device)

        self._pre_train_domain_detector(network, train_loader, log_prefix)

        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets, srcs = data
                inputs, targets, srcs = (inputs.to(self.device),
                                         targets.to(self.device),
                                         srcs.long().to(self.device))

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, srcs, network)
                loss.loss.backward()
                optimizer.step()

                current_loss += loss.loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                [self.train_metrics.update(f'train_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            loss = current_loss / batch_number
            if loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = loss
                best_network_weights = network.state_dict()

        self.logger.info('Training process has finished.')
        network.load_state_dict(best_network_weights)
        return network

    def evaluate(self, loss_function, network, loader, log_prefix='A', epoch_id=0):
        current_loss = 0.
        network.eval()

        store_raw_data = epoch_id == 0 or epoch_id == 49

        with torch.no_grad():
            all_outputs = []
            all_targets = []
            raw_data = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs, targets, None, network, validation=True)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                [self.valid_metrics.update(f'valid_{log_prefix}/{metric_name}', value.item())
                 for metric_name, value in loss._asdict().items()]

                current_loss += loss.loss.item()

                output = moe_outputs.weighted_outputs

                all_outputs.extend((output.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

                if store_raw_data:
                    y = moe_outputs.weighted_outputs.detach().cpu().numpy()
                    experts_outputs = moe_outputs.experts_outputs.detach().cpu().numpy()
                    gate = moe_outputs.gate_probs.detach().cpu().numpy()
                    domain = moe_outputs.domain_outputs.detach().cpu().numpy()
                    targets = targets.cpu().numpy().astype(int)
                    for i in range(output.shape[0]):
                        row = y[i].tolist() + experts_outputs[i].flatten().tolist() \
                            + gate[i].tolist() + domain[i].tolist() + [targets[i].tolist()]
                        raw_data.append(row)

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        # save results to file
        desc_dict = {
            'DATASET': log_prefix,
            'run_name': self.config['name'],
            'run_id': self.config.save_dir.name,
            'epoch': epoch_id
        }
        output_file = self.config.save_dir / 'results.xlsx'
        report = classification_report(output=all_outputs, target=all_targets)
        save_results_to_file(output_file, dict(report), desc_dict)

        if store_raw_data:
            num_expert = network.num_experts
            columns = ['Y']
            for i in range(num_expert):
                columns.append(f'E{i+1}')
            for i in range(num_expert):
                columns.append(f'G{i+1}')
            for i in range(4):  # domain are fixed
                columns.append(f'D{i+1}')
            columns.append('T')
            output_file = self.config.save_dir / f'raw_data_{log_prefix}_{epoch_id:03d}.xlsx'
            pd.DataFrame(raw_data, columns=columns).to_excel(output_file)

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)

    def _pre_train_domain_detector(self, network, train_loader, log_prefix):
        num_epochs = 20
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        loss_function = torch.nn.CrossEntropyLoss()
        len_epoch = len(train_loader)

        self.logger.info(f'Pre-Train domain detector for run {log_prefix}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, _, srcs = data
                inputs, srcs = inputs.to(self.device), srcs.long().to(self.device)

                optimizer.zero_grad()
                moe_outputs = network(inputs)
                loss = loss_function(moe_outputs.domain_outputs, srcs)
                loss += .1 * torch.sum(.5 - torch.abs(.5 - moe_outputs.domain_outputs))
                loss.backward()
                optimizer.step()

                current_loss += loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                self.train_metrics.update(f'train_{log_prefix}/domain_pre_train_loss',
                                          loss.item())

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Domain - Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/domain_pre_train_loss_epoch',
                                      current_loss / batch_number)

        self.logger.info('Domain - Training process has finished.')


class TrainerMultiModelFusion:
    """
    Trainer class for multi-dataset model fusion architecture
    """
    def __init__(self, metric_ftns, config, device,
                 dataset_list, **kwargs):
        """

        :param metric_ftns: list of metric functions
        :param config: config dict
        :param device: torch device
        :param dataset_list: list of pairs (datasetX_train_loader, datasetX_adapt_loader)
        :param kwargs:
        """
        assert dataset_list and len(dataset_list) > 0
        self.config = config
        self.device = device
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])
        self.text_embedding_size = self.config['text_embedding_size'] \
            if 'text_embedding_size' in self.config else 768

        self.metric_ftns = metric_ftns

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        self.start_epoch = 1
        self.checkpoint_dir = config.save_dir

        # setup visualization writer instance
        self.writer = TensorboardWriter(config.log_dir, self.logger, cfg_trainer['tensorboard'])

        self.datasets = dataset_list
        self.num_samples_target = self.config["num_samples_target"]

        self.log_step = int(np.sqrt(self.config['dataset1_train_loader/args/batch_size'] or 16))

        metric_names = get_label_classification_report()
        print('USE ONLY', *metric_names)

        m = [f'train_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'train_{c}/loss_epoch' for c in 'ABCDE']

        self.train_metrics = MetricTracker(*m, writer=self.writer)

        m = [f'valid_{c}/{metric_name}' for c in 'ABCDE' for metric_name in LossResultWithDomain._fields]
        m += [f'valid_{c}/loss_epoch' for c in 'ABCDE']
        m += [f'valid_{c}/metrics/{m}' for c in 'ABCDE' for m in get_label_classification_report()]
        self.valid_metrics = MetricTracker(*m, writer=self.writer)

        self.training_step = 0

    def train(self):
        self.training_step = 0
        batch_sizes = [self.config['dataset1_train_loader/args/batch_size'] or 16,
                       self.config['dataset2_train_loader/args/batch_size'] or 16,
                       self.config['dataset3_train_loader/args/batch_size'] or 16,
                       self.config['dataset4_train_loader/args/batch_size'] or 16,
                       self.config['dataset5_train_loader/args/batch_size'] or 16]


        for i, (train_loader, valid_loader, test_loader, dataset_name) in enumerate(self.datasets):
            main_label_prefix = chr(ord('A') + i) + '_'

            model_list = []
            model = TextClassifierModel(self.text_embedding_size)

            idx_datasets = list(range(len(self.datasets)))
            np.random.shuffle(idx_datasets)
            for j in idx_datasets:
                if i != j:
                    j_train_loader, j_valid_loader, j_test_loader, j_dataset_name = self.datasets[j]
                    j_train_dataset_df = j_train_loader.dataset.data

                    class_weights = self.compute_class_weights(j_train_dataset_df)
                    loss_function = BinaryCrossEntropy(class_weights=class_weights)

                    self.train_on_dataset(model, j_train_loader, j_valid_loader,
                                          loss_function, log_prefix=main_label_prefix+chr(ord('A') + j))

                    model = self.merge_models(model_list, model)

            self.logger.info('start adapt phase')
            adapt_data_loader = create_adapt_dataset(train_loader)
            df = adapt_data_loader.dataset.data
            class_weights = self.compute_class_weights(df)
            loss_function = BinaryCrossEntropy(class_weights=class_weights)
            self.train_on_dataset(model, adapt_data_loader, None,
                                  loss_function, log_prefix=main_label_prefix + '_adapt')

            self.logger.info('start test phase')
            self.evaluate(BinaryCrossEntropy(), model, test_loader, log_prefix=chr(ord('A') + i))

        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def train_on_dataset(self, network, train_loader, val_loader, loss_function, log_prefix='A'):
        best_loss = np.inf
        best_network_weights = None

        num_epochs = self.config['trainer/epochs']
        len_epoch = len(train_loader)

        network.to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        self.logger.info(f'Model:\n {network}')

        for epoch in range(0, num_epochs):
            current_loss = 0
            batch_number = 0
            network.train()

            # Iterate over the DataLoader for training data
            for batch_idx, data in enumerate(train_loader, 0):
                inputs, targets = data
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                outputs = network(inputs)
                loss = loss_function(outputs, targets)

                loss.backward()
                optimizer.step()

                current_loss += loss.item()

                self.writer.set_step(self.training_step)
                batch_number += 1
                self.training_step += 1
                self.train_metrics.update(f'train_{log_prefix}/loss', loss.item())

                if batch_idx % self.log_step == 0:
                    self.logger.debug('Train Epoch: {} ({}%) Loss: {:.6f}'.format(
                        epoch,
                        f'{batch_idx / len_epoch * 100:.0f}',
                        loss.item()))

            self.train_metrics.update(f'train_{log_prefix}/loss_epoch',
                                      current_loss / batch_number)

            log = self.train_metrics.result()
            log['epoch'] = epoch
            for key, value in log.items():
                if key.startswith(f'train_{log_prefix}'):
                    self.logger.info('    {:15s}: {}'.format(str(key), value))

            if val_loader is not None:
                val_loss = self.evaluate(loss_function, network, val_loader,
                                     log_prefix=log_prefix, epoch_id=epoch)
            else:
                val_loss = current_loss / batch_number

            if val_loss < best_loss:
                filename = str(self.checkpoint_dir / f'checkpoint-model-{log_prefix}.pth')
                save_model(network, filename)
                best_loss = val_loss
                best_network_weights = network.state_dict()

        self.logger.info('Training process has finished.')

        network.load_state_dict(best_network_weights)
        network.eval()
        return network

    def evaluate(self, loss_function, network, loader, log_prefix='A', epoch_id=0):
        current_loss = 0.
        network.eval()

        network.to(self.device)

        with torch.no_grad():
            all_outputs = []
            all_targets = []

            for batch_idx, (inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                outputs = network(inputs)
                loss = loss_function(outputs, targets)

                self.writer.set_step(self.training_step, 'valid')
                self.training_step += 1
                self.train_metrics.update(f'valid_{log_prefix}/loss', loss.item())

                current_loss += loss.item()

                all_outputs.extend((outputs.detach().cpu().numpy() >= .5).astype(int))
                all_targets.extend(targets.cpu().numpy().astype(int))

            all_outputs = np.array(all_outputs)
            all_targets = np.array(all_targets)

            self.valid_metrics.process_metrics(self.metric_ftns,
                                               f'valid_{log_prefix}/metrics/',
                                               all_outputs, all_targets)

        # add histogram of model parameters to the tensorboard
        for name, p in network.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        log = self.valid_metrics.result()
        for key, value in log.items():
            if key.startswith(f'valid_{log_prefix}'):
                self.logger.info('    {:15s}: {}'.format(str(key), value))

        # save results to file
        desc_dict = {
            'DATASET': log_prefix,
            'run_name': self.config['name'],
            'run_id': self.config.save_dir.name,
            'epoch': epoch_id
        }
        output_file = self.config.save_dir / 'results.xlsx'
        report = classification_report(output=all_outputs, target=all_targets)
        save_results_to_file(output_file, dict(report), desc_dict)

        if 'metric_validation' in self.config:
            metric_name = self.config["metric_validation"]
            return log[metric_name] if metric_name in log else None
        return current_loss / len(loader)

    def compute_class_weights(self, j_train_dataset_df):
        class_counts = j_train_dataset_df['label'].value_counts()

        class_weights = [1.0 / count for label, count in sorted(class_counts.items())]

        self.logger.info(f'class_weights: {class_weights}')
        return class_weights

    def merge_models(self, model_list, model):
        model_list.append(model.cpu().state_dict())
        if len(model_list) == 1:
            new_model = TextClassifierModel(self.text_embedding_size)
            new_model.load_state_dict(model_list[0])
            return new_model

        new_model_weights = {}
        diff_vectors = defaultdict(list)

        theta0 = model_list[0]
        for model_t in model_list[1:]:
            for name, weights in model_t.items():
                tau = weights - theta0[name]
                diff_vectors[name].append(tau)

        alpha = 1

        for name, diff_list in diff_vectors.items():
            all_diffs = torch.stack(diff_list)
            idx_all_diffs = torch.min(torch.abs(all_diffs), dim=0).indices
            result_tensor = torch.gather(all_diffs, 0, idx_all_diffs.unsqueeze(0)).squeeze(0)
            new_model_weights[name] = theta0[name] + alpha * result_tensor

            self.logger.info(f'Model update {name}: {torch.mean(torch.abs(result_tensor))} +/- {torch.std(torch.abs(result_tensor))}')

        new_model = TextClassifierModel(self.text_embedding_size)
        new_model.load_state_dict(new_model_weights)
        return new_model

class TrainerMultiModelFusionBiderectional(TrainerMultiModelFusion):
    def train(self):
        self.training_step = 0


        for i, (train_loader, valid_loader, test_loader, dataset_name) in enumerate(self.datasets):
            main_label_prefix = chr(ord('A') + i) + '_'

            model_list = defaultdict()

            idx_datasets = list(range(len(self.datasets)))
            prev = 0
            first_step = True

            for j in idx_datasets:
                if i != j:

                    if first_step:
                        prev = j
                        first_step = False

                    j_train_loader, j_valid_loader, j_test_loader, j_dataset_name = self.datasets[j]
                    j_train_dataset_df = j_train_loader.dataset.data

                    class_weights = self.compute_class_weights(j_train_dataset_df)
                    loss_function = BinaryCrossEntropy(class_weights=class_weights)
                    model = TextClassifierModel(self.text_embedding_size)

                    model = self.train_on_dataset(model, j_train_loader, j_valid_loader, loss_function,
                                                  log_prefix=main_label_prefix + chr(ord('A') + j))
                    model_list[j] = model

            prev_model = model_list[prev]
            prev_train_loader, _, _, _ = self.datasets[prev]
            prev_label = chr(ord('A') + prev)
            self.first_step = True

            for j in idx_datasets:
                if i != j and prev != j:
                    j_train_loader, j_valid_loader, j_test_loader, j_dataset_name = self.datasets[j]
                    j_train_dataset_df = j_train_loader.dataset.data

                    class_weights = self.compute_class_weights(j_train_dataset_df)
                    loss_function = BinaryCrossEntropy(class_weights=class_weights)
                    model_prev1 = self.train_on_dataset(prev_model, j_train_loader, None, loss_function,
                                                        log_prefix=main_label_prefix + 'adapt_' + prev_label)

                    prev_train_dataset_df = prev_train_loader.dataset.data
                    class_weights = self.compute_class_weights(prev_train_dataset_df)
                    loss_function = BinaryCrossEntropy(class_weights=class_weights)
                    model_j1 = self.train_on_dataset(model_list[j], prev_train_loader, None, loss_function,
                                                     log_prefix=main_label_prefix + 'adapt_' + prev_label + chr(ord('A') + j))

                    prev_model = self.merge_models(model_prev1, model_j1)
                    prev_train_loader = self.merge_datasets_to_dataloaders(j_train_dataset_df, prev_train_dataset_df)
                    prev_label = prev_label + chr(ord('A') + j)

            # Adapt - Target Domain
            prev_model = self.domain_adaptation(train_loader, prev_model, main_label_prefix)
            # prev_model = self.domain_adaptation_with_merging(train_loader, prev_train_loader, prev_model,
            #                                                     main_label_prefix, prev_label)

            self.logger.info('start test phase')
            self.evaluate(BinaryCrossEntropy(), prev_model, test_loader, log_prefix=chr(ord('A') + i))

        print(f'Sim end. Result folder is {self.config.save_dir}')
        output_result_file = self.config.save_dir / "results_macro_f1.xlsx"
        if output_result_file.exists():
            df = pd.read_excel(output_result_file)
            print(df.head(100))

    def domain_adaptation(self, train_loader, prev_model, main_label_prefix):
        self.logger.info(f'start target domain adapt phase with: {self.num_samples_target} samples')
        adapt_data_loader = create_adapt_dataset(train_loader, self.num_samples_target)
        df = adapt_data_loader.dataset.data
        class_weights = self.compute_class_weights(df)
        loss_function = BinaryCrossEntropy(class_weights=class_weights)
        prev_model = self.train_on_dataset(prev_model, adapt_data_loader, None,
                                           loss_function, log_prefix=main_label_prefix + '_adapt')
        return prev_model

    def domain_adaptation_with_merging(self, train_loader, prev_train_loader, prev_model, main_label_prefix, prev_label):
        self.logger.info(f'start target domain adapt phase with: {self.num_samples_target} samples')
        adapt_data_loader = create_adapt_dataset(train_loader, self.num_samples_target)
        df = adapt_data_loader.dataset.data
        class_weights = self.compute_class_weights(df)
        loss_function = BinaryCrossEntropy(class_weights=class_weights)

        # Train target model
        model_target = TextClassifierModel(self.text_embedding_size)
        model_target = self.train_on_dataset(model_target, adapt_data_loader, None, loss_function,
                                             log_prefix = main_label_prefix + main_label_prefix)

        # Adapt prev model on target dataset
        model_prev1 = self.train_on_dataset(prev_model, adapt_data_loader, None, loss_function,
                                            log_prefix=main_label_prefix + 'domain_adapt' + prev_label)

        # Adapt target model on prev dataset
        prev_train_dataset_df = prev_train_loader.dataset.data
        class_weights = self.compute_class_weights(prev_train_dataset_df)
        loss_function = BinaryCrossEntropy(class_weights=class_weights)
        model_target1 = self.train_on_dataset(model_target, prev_train_loader, None, loss_function,
                                         log_prefix=main_label_prefix + 'domain_adapt_' + prev_label + main_label_prefix)

        prev_model = self.merge_models(model_prev1, model_target1)
        return prev_model


    def merge_models(self, model1, model2, threshold=1e-2):
        new_model_weights = {}

        for (name, weights1), (_, weights2) in zip(model1.named_parameters(), model2.named_parameters()):
            tau = (weights1 - weights2).abs()
            if 'weight' in name:
                mask = torch.zeros(tau.shape[0], tau.shape[1]).to(weights1.device)
            else: # bias
                mask = torch.zeros(tau.shape[0]).to(weights1.device)
            mask[torch.where(tau > threshold)] = 1.

            # new_model_weights[name] = weights1 * mask
            new_model_weights[name] = (weights1 + weights2)/2 * mask

        new_model = TextClassifierModel(self.text_embedding_size)
        new_model.load_state_dict(new_model_weights)

        for name, p in new_model.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        return new_model

    def merge_datasets_to_dataloaders(self, dataset1, dataset2, num_samples=500):
        d1, _ = train_test_split(dataset1, train_size=num_samples, stratify=dataset1['label'])

        if self.first_step:
            dataset2, _ = train_test_split(dataset2, train_size=num_samples, stratify=dataset2['label'])
            self.first_step = False

        df = pd.concat([d1, dataset2], ignore_index=True)
        text_dataset = TextDataset(df)
        return DataLoader(text_dataset, batch_size=64, shuffle=True)