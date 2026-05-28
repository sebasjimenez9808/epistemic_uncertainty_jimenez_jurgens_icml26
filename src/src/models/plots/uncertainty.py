import warnings
from typing import List, Dict

import numpy as np
import os
from src.models.plots.data_plots import DataPlots
from src.utils.format_models_output import read_model


class ResultsLoader:
    """
    Uncertainty plots for the model.
    """

    def __init__(self, data_object: DataPlots, model_type: str, model_name: str,
                 sample_size: int, seed: int, max_epochs: int):
        """
        Initialize the UncertaintyPlots class.
        model_type: str as mlp or mean-variance, ...
        model_name: str as Bootstrap, LaplaceNet, DeepEnsemble, Reference, ...
        model_version: int as 0, 1, 2, ... (it's an index indicator of the model's parameterization)
        """

        self.model = None
        self.model_version = None
        self.model_type = model_type
        self.model_name = model_name
        self.data_object = data_object
        self.sample_size = sample_size
        self.seed = seed
        self.max_epochs = max_epochs
        self.load_model()

    def get_sorted_data_from_models(self):
        self.model['predictions_mean'] = np.array(self.model['predictions_mean'])[self.data_object.sorted_indices]
        self.model['aleatoric_uncertainty_variance'] = np.array(self.model['aleatoric_uncertainty_variance'])[self.data_object.sorted_indices]
        self.model['epistemic_uncertainty_variance'] = np.array(self.model['epistemic_uncertainty_variance'])[self.data_object.sorted_indices]
        self.model['epistemic_uncertainty_distance'] = np.array(self.model['epistemic_uncertainty_distance'])[
            self.data_object.sorted_indices]
        self.model['aleatoric_uncertainty_distance'] = np.array(self.model['aleatoric_uncertainty_distance'])[
            self.data_object.sorted_indices]
        self.model['epistemic_uncertainty_loss'] = np.array(self.model['epistemic_uncertainty_loss'])[
            self.data_object.sorted_indices]
        self.model['aleatoric_uncertainty_loss'] = np.array(self.model['aleatoric_uncertainty_loss'])[
            self.data_object.sorted_indices]

    def replace_all_uncertainties_inf_with_max(self):
        """
        Replace all infinities in the uncertainties with the maximum value.
        """
        self.model['epistemic_uncertainty_variance'][np.isinf(self.model['epistemic_uncertainty_variance'])] = np.min([100, np.max(
            self.model['epistemic_uncertainty_variance'][~np.isinf(self.model['epistemic_uncertainty_variance'])])])
        self.model['aleatoric_uncertainty_variance'][np.isinf(self.model['aleatoric_uncertainty_variance'])] = np.min([100, np.max(
            self.model['aleatoric_uncertainty_variance'][~np.isinf(self.model['aleatoric_uncertainty_variance'])])])
        # replace values > 100 with 100
        self.model['epistemic_uncertainty_variance'][self.model['epistemic_uncertainty_variance'] > 100] = 100
        self.model['aleatoric_uncertainty_variance'][self.model['aleatoric_uncertainty_variance'] > 100] = 100

    def _get_bias(self):
        """
        Get the bias of the model.
        """
        if self.data_object.denoised_labels is None:
            return 0
        bias = np.abs(self.model['predictions_mean'] - self.data_object.denoised_labels)
        # replace ifninity with max value
        bias[np.isinf(bias)] = np.max(bias[~np.isinf(bias)])
        return bias

    def _get_distance_to_gt_aleatoric_uncertainties(self):
        """
        Get the distance to ground truth aleatoric uncertainties.
        """
        distance = np.abs(np.sqrt(self.model['aleatoric_uncertainty_variance']))# - self.data_object.noise)
        # replace infinity with max value
        distance[np.isinf(distance)] = np.max(distance[~np.isinf(distance)])
        return distance

    def load_model(self):
        """
        Load the model based on the model type and name.
        """
        model_folder = f"../data/epistemicUncertainty/experiments_results/{self.data_object.dataset}/{self.model_type}/{self.model_name}/N={self.sample_size}/seed_{self.seed}"
        versions_in_folder = [f for f in os.listdir(model_folder) if "." not in f]
        if len(versions_in_folder) == 0:
            raise ValueError(f"No model found in {model_folder}")
        for version in versions_in_folder:
            file_in_folder = os.listdir(os.path.join(model_folder, version))[0]
            if f"me_{self.max_epochs}" in file_in_folder:
                self.model_version = version.split("_")[-1]
                break
        if self.model_version is None:
            self.model_version = versions_in_folder[-1].split("_")[-1]
        model_folder = f"../data/epistemicUncertainty/experiments_results/{self.data_object.dataset}/{self.model_type}/{self.model_name}/N={self.sample_size}/seed_{self.seed}/seed_{self.seed}_{self.model_version}"
        file_in_folder = os.listdir(model_folder)
        if len(file_in_folder) != 1:
            raise ValueError(f"Expected only one model file, but found {len(file_in_folder)}")
        self.model = read_model(model_name=file_in_folder[0].replace('.json', ''), path=model_folder)
        self.get_sorted_data_from_models()
        self.replace_all_uncertainties_inf_with_max()
        self.model['bias'] = self._get_bias()
        self.model['distance_to_gt_aleatoric_uncertainty'] = self._get_distance_to_gt_aleatoric_uncertainties()


    def get_max_uncertainty_value(self):
        """
        Get the maximum uncertainty value from the model.
        """
        max_uncertainty = max(np.max(self.model['epistemic_uncertainty_variance']),
                              np.max(self.model['aleatoric_uncertainty_variance']),
                              np.max(self.model['epistemic_uncertainty_distance']),
                              np.max(self.model['aleatoric_uncertainty_distance']),
                              np.max(self.model['epistemic_uncertainty_loss']),
                              np.max(self.model['aleatoric_uncertainty_loss']))
        return max_uncertainty


class ModelManager:
    def __init__(self, dataset: str, model_type: str, model_names: List,
                 sample_sizes: List, seeds: List, max_epochs: List,
                 custom_data_params: List[Dict]):
        self.data_variability = None
        self.procedural_variability = None
        self.vectorized_estimates = None
        self.variance = None
        self.squared_bias = None
        self.data_object = [DataPlots(dataset, custom_data_param) for custom_data_param in custom_data_params]
        self.model_type = model_type
        self.model_names = model_names
        self.sample_sizes = sample_sizes
        self.seeds = seeds
        self.max_epochs = max_epochs
        self.models = {}
        self.add_models()
        self.estimates = None

    def add_models(self):
        for i, model_name in enumerate(self.model_names):
            try:
                self.models[f"{model_name}_{self.sample_sizes[i]}_{self.seeds[i]}_{self.max_epochs[i]}"] = ResultsLoader(self.data_object[i], self.model_type, model_name,
                                                    sample_size=self.sample_sizes[i], seed=self.seeds[i], max_epochs=self.max_epochs[i])
            except Exception as e:
                warnings.warn(
                    f"Error loading model {model_name} with sample size {self.sample_sizes[i]} "
                    f"and seed {self.seeds[i]} and max_epochs {self.max_epochs[i]}: {e}"
                )
                continue


    def get_model(self, model_key: str) -> ResultsLoader:
        return self.models[model_key]

    def list_models(self) -> List[str]:
        return list(self.models.keys())

    def get_mean_estimates(self):
        """
        Aggregates the results across different models (e.g. different seeds - datasets used to fit models)
        :return:
        """
        measures = ['predictions_mean', "bias", "aleatoric_uncertainty_variance", "epistemic_uncertainty_variance",
                    "distance_to_gt_aleatoric_uncertainty"]
        estimates = {
            measure: {
                "mean": round(np.mean([np.mean(model.model[measure]) for model in self.models.values()]), 3),
                "std": round(np.std([np.std(model.model[measure]) for model in self.models.values()]), 3)
            } for measure in measures
        }
        self.estimates = estimates

    def get_vectorized_estimates(self):
        """
        Aggregates the results across different models (e.g. different seeds - datasets used to fit models)
        :return:
        """
        measures = ['predictions_mean', "bias", "aleatoric_uncertainty_variance", "epistemic_uncertainty_variance"]
        estimates = {
            measure: {
                "mean": np.mean([model.model[measure] for model in self.models.values()], axis=0),
                "std": np.std([model.model[measure] for model in self.models.values()], axis=0)
            }
            for measure in measures
        }
        estimates["procedural_variability"] = {
            "mean": np.mean([model.model['epistemic_uncertainty_variance'] for model in self.models.values()], axis=0),
            "std": np.std([model.model['epistemic_uncertainty_variance'] for model in self.models.values()], axis=0)
        }
        estimates["data_variability"] = {
            "mean": np.var([model.model['predictions_mean'] for model in self.models.values()], axis=0),
            "std": np.std([model.model['predictions_mean'] for model in self.models.values()], axis=0)
        }
        self.vectorized_estimates = estimates
        
    def get_bias_variance_decomposition(self):
        if self.estimates is None:
            raise ValueError("Estimates not calculated. Call get_mean_estimates() first.")
        self.squared_bias = np.square(self.vectorized_estimates['predictions_mean']['mean'] - self.data_object[0].denoised_labels)
        
        self.variance = np.mean([np.square(model.model['predictions_mean'] - self.vectorized_estimates['predictions_mean']['mean']) for model in self.models.values()], axis=0)

    def get_procedural_variability(self):
        """
        Get the procedural variability of the model.
        :return:
        """
        vectorized_procedural_variability = np.mean([model.model['epistemic_uncertainty_variance'] for model in self.models.values()], axis=0)
        mean_procedural_variability = np.mean(vectorized_procedural_variability)

        x_test = self.data_object[0].x_test
        x_before_mask = x_test <= 0.4
        x_after_mask = x_test > 0.4
        vectorized_procedural_variability_before = np.mean([model.model['epistemic_uncertainty_variance'][x_before_mask] for model in self.models.values()], axis=0)
        mean_procedural_variability_before = np.mean(vectorized_procedural_variability_before)
        vectorized_procedural_variability_after = np.mean([model.model['epistemic_uncertainty_variance'][x_after_mask] for model in self.models.values()], axis=0)
        mean_procedural_variability_after = np.mean(vectorized_procedural_variability_after)
        self.procedural_variability = {
            "mean_procedural_variability": round(mean_procedural_variability, 2),
            "mean_procedural_variability_before": round(mean_procedural_variability_before, 2),
            "mean_procedural_variability_after": round(mean_procedural_variability_after, 2)
        }

    def get_data_variability(self):
        """
        Get the data variability of the model.
        :return:
        """
        vectorized_data_variability = np.var(
            [model.model['predictions_mean'] for model in self.models.values()], axis=0)
        mean_data_variability = np.mean(vectorized_data_variability)

        x_test = self.data_object[0].x_test
        x_before_mask = x_test <= 0.4
        x_after_mask = x_test > 0.4
        vectorized_data_variability_before = np.var(
            [model.model['predictions_mean'][x_before_mask] for model in self.models.values()], axis=0)
        mean_data_variability_before = np.mean(vectorized_data_variability_before)
        vectorized_data_variability_after = np.var(
            [model.model['predictions_mean'][x_after_mask] for model in self.models.values()], axis=0)
        mean_data_variability_after = np.mean(vectorized_data_variability_after)
        self.data_variability = {
            "mean_data_variability": round(mean_data_variability, 5),
            "mean_data_variability_before": round(mean_data_variability_before, 5),
            "mean_data_variability_after": round(mean_data_variability_after, 5),
            "data_variability": vectorized_data_variability,
            "data_variability_before": vectorized_data_variability_before,
            "data_variability_after": vectorized_data_variability_after
        }