from typing import Dict

import numpy as np

from src.models.data_models import _init_data_loader
from src.models.data_models.toy_data.data_generator import generate_variable_noise, generate_custom_noise
from src.utils.models_config import get_data_config
from src.utils.useful_operations import torch_to_array, array_to_torch


class DataPlots:
    def __init__(self, dataset: str, custom_data_params: Dict):
        self.y_train = None
        self.x_train = None
        self.dataset = dataset
        self.denoised_labels = None
        self.sorted_indices = None
        self.y_test = None
        self.model = None
        self.noise = None # noise is the std of the noise distribution
        self.x_test = None
        self.data_config = None
        self.data_loader = None
        self.custom_data_params = custom_data_params
        self.load_data()

    def _get_data_config(self):
        return get_data_config(self.dataset, self.custom_data_params)

    def _get_data_loader(self):
        return _init_data_loader(**self.data_config.model_dump(exclude_none=True))

    def _get_x_test_data(self):
        return self.data_loader.test_dataloader().dataset.x
    
    def _get_x_train_data(self):
        return self.data_loader.train_dataloader().dataset.x
    
    def _get_y_train_data(self):
        return self.data_loader.train_dataloader().dataset.y

    def _get_noise(self):
        """
        Generate noise based on the dataset.
        """
        if self.dataset == "cubic_data":
            noise = generate_variable_noise(self.x_test, constant=0.3, eps_std=3,
                                            increase_at_center=True, seed=50,
                                            return_only_noise=True)
        elif self.dataset == "sine_data":
            noise = generate_custom_noise(self.x_test, noise_fct=lambda x: (x ** 4), return_only_noise=True)
        elif self.dataset == "taxi_data":
            # For real data, noise is not generated but read from the dataset
            noise = array_to_torch(np.zeros_like(self.x_test))
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

        return np.square(torch_to_array(noise))

    def _get_true_label(self):
        if self.dataset == "cubic_data":
            #true_label = 0.5 * self.x_test ** 3
            true_label = self.data_config.data_fct_test(self.x_test)
        elif self.dataset == "sine_data":
            true_label = np.sin(1 / (5 * (self.x_test ** 3)))
        elif self.dataset == "taxi_data":
            true_label = self.y_test
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

        return true_label

    def _get_test_data_arrays(self):
        """
        Get the test data arrays.
        """
        self.x_test = torch_to_array(self.x_test)
        y_test = torch_to_array(self.data_loader.test_dataloader().dataset.y)
        return y_test
    
    def _get_train_data_arrays(self):
        """
        Get the train data arrays.
        """
        self.x_train = torch_to_array(self.x_train)
        y_train = torch_to_array(self.data_loader.train_dataloader().dataset.y)
        return y_train

    def _sort_x_and_y(self):
        """
        Sort x_test and y_test based on the sorted indices.
        """
        self.x_test = self.x_test[self.sorted_indices]
        self.y_test = self.y_test[self.sorted_indices]

    def _sort_noise(self):
        """
        Sort noise based on the sorted indices. Needs to be separated in case noise is not loaded.
        """
        self.noise = self.noise[self.sorted_indices]

    def load_data(self):
        """
        Load the data for the model.
        """
        self.data_config = self._get_data_config()
        self.data_loader = self._get_data_loader()
        self.x_test = self._get_x_test_data()
        self.x_train = self._get_x_train_data()
        self.noise = self._get_noise()
        self.y_test = self._get_test_data_arrays()
        self.y_train = self._get_train_data_arrays()
        self.sorted_indices = np.argsort(self.x_test)
        self._sort_x_and_y()
        self._sort_noise()
        self.denoised_labels = self._get_true_label()