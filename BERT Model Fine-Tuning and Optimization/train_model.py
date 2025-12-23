"""
Code for Problem 1 of HW 2.
"""
import pickle
from typing import Any, Dict

import evaluate
import numpy as np
import optuna
from datasets import Dataset, load_dataset
from transformers import BertTokenizerFast, BertForSequenceClassification, \
    Trainer, TrainingArguments, EvalPrediction


def preprocess_dataset(dataset: Dataset, tokenizer: BertTokenizerFast) \
        -> Dataset:
    """
    Problem 1d: Implement this function.

    Preprocesses a dataset using a Hugging Face Tokenizer and prepares
    it for use in a Hugging Face Trainer.

    :param dataset: A dataset
    :param tokenizer: A tokenizer
    :return: The dataset, prepreprocessed using the tokenizer
    """

    return dataset.map(lambda examples: tokenizer(
        examples["text"],
        padding="max_length", #Pad to max length (512 tokens)
        truncation=True, #Truncate text if it exceeds the max length
        max_length=512, # recommended from the paper
        return_attention_mask=True,
        return_token_type_ids=True
    ), batched=True)



def init_model(trial: Any, model_name: str, use_bitfit: bool = False) -> \
        BertForSequenceClassification:
    """
    Problem 2a: Implement this function.

    This function should be passed to your Trainer's model_init keyword
    argument. It will be used by the Trainer to initialize a new model
    for each hyperparameter tuning trial. Your implementation of this
    function should support training with BitFit by freezing all non-
    bias parameters of the initialized model.

    :param trial: This parameter is required by the Trainer, but it will
        not be used for this problem. Please ignore it
    :param model_name: The identifier listed in the Hugging Face Model
        Hub for the pre-trained model that will be loaded
    :param use_bitfit: If True, then all parameters will be frozen other
        than bias terms
    :return: A newly initialized pre-trained Transformer classifier
    """
    # Load pre-trained BERT classifier model
    model = BertForSequenceClassification.from_pretrained(model_name)


    if use_bitfit:
        # Freeze all non-bias parameters
        for name, param in model.named_parameters():
            if "bias" not in name:
                param.requires_grad = False

    return model



def init_trainer(model_name: str, train_data: Dataset, val_data: Dataset,
                 use_bitfit: bool = False) -> Trainer:
    """
    Prolem 2b: Implement this function.

    Creates a Trainer object that will be used to fine-tune a BERT-tiny
    model on the IMDb dataset. The Trainer should fulfill the criteria
    listed in the problem set.

    :param model_name: The identifier listed in the Hugging Face Model
        Hub for the pre-trained model that will be fine-tuned
    :param train_data: The training data used to fine-tune the model
    :param val_data: The validation data used for hyperparameter tuning
    :param use_bitfit: If True, then all parameters will be frozen other
        than bias terms
    :return: A Trainer used for training
    """
    accuracy_evaluation = evaluate.load("accuracy")

    training_args = TrainingArguments(
        output_dir="checkpoints", #Where checkpoints will be saved
        evaluation_strategy="epoch", #evaluate after each epoch
        save_strategy="epoch",
        per_device_train_batch_size=8,  
        per_device_eval_batch_size=8,
        num_train_epochs=4,  # Problem 1c
        save_total_limit=5,
        metric_for_best_model="accuracy", #Use accuracy to determine best model
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model_init=lambda trial: init_model(trial, model_name, use_bitfit), #Create model using init_model()
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        compute_metrics=lambda eval_pred: {   #define how accuracy is computed
            "accuracy": accuracy_evaluation.compute(
                predictions=eval_pred.predictions.argmax(axis=-1), references=eval_pred.label_ids
            )["accuracy"]
        }
    )

    return trainer



def hyperparameter_search_settings() -> Dict[str, Any]:
    """
    Problem 2c: Implement this function.

    Returns keyword arguments passed to Trainer.hyperparameter_search.
    Your hyperparameter search must satisfy the criteria listed in the
    problem set.

    :return: Keyword arguments for Trainer.hyperparameter_search
    """
    return {
        "hp_space": lambda trial: {
            "learning_rate": trial.suggest_categorical("learning_rate", [3e-4, 1e-4, 5e-5, 3e-5]), # Problem 1c
            "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [8, 16, 32, 64, 128]), #Problem 1c
        },
        "direction": "maximize",
        "n_trials": 20,
        "sampler": optuna.samplers.GridSampler(
            {
                "learning_rate": (3e-4, 1e-4, 5e-5, 3e-5),
                "per_device_train_batch_size": (8, 16, 32, 64, 128),
            }
        ),
    }



if __name__ == "__main__":  # Use this script to train your model
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_bitfit", type=bool, default=False)
    args = parser.parse_args()

    model_name = "prajjwal1/bert-tiny"

    # Load IMDb dataset and create validation split
    imdb = load_dataset("imdb")
    split = imdb["train"].train_test_split(.2, seed=3463)
    imdb["train"] = split["train"]
    imdb["val"] = split["test"]
    del imdb["unsupervised"]  #Remove unsupervised data (not needed for classification)
    del imdb["test"]

    # Preprocess the dataset for the trainer
    tokenizer = BertTokenizerFast.from_pretrained(model_name)

    imdb["train"] = preprocess_dataset(imdb["train"], tokenizer)
    imdb["val"] = preprocess_dataset(imdb["val"], tokenizer)

    # Set up trainer
    trainer = init_trainer(model_name, imdb["train"], imdb["val"],
                           use_bitfit=args.use_bitfit)

    # Train and save the best hyperparameters
    best = trainer.hyperparameter_search(**hyperparameter_search_settings())
    filename="train_results_with_bitfit.p" if args.use_bitfit else "train_results_without_bitfit.p"
    with open(filename, "wb") as f:
        pickle.dump(best, f)
