"""
Code for Problem 1 of HW 2.
"""
import pickle

import evaluate
from datasets import load_dataset
from transformers import BertTokenizerFast, BertForSequenceClassification, \
    Trainer, TrainingArguments

from train_model import preprocess_dataset


def init_tester(directory: str) -> Trainer:
    """
    Prolem 2b: Implement this function.

    Creates a Trainer object that will be used to test a fine-tuned
    model on the IMDb test set. The Trainer should fulfill the criteria
    listed in the problem set.

    :param directory: The directory where the model being tested is
        saved
    :return: A Trainer used for testing
    """
    model = BertForSequenceClassification.from_pretrained(directory)
    accuracy_evaluation = evaluate.load("accuracy")

    training_args = TrainingArguments(
        output_dir=directory,
        do_train=False,  # testing only
        do_eval=True,  # Enable evaluation
        per_device_eval_batch_size=8,  
        evaluation_strategy="no", #No need to evaluate after epochs since we're testing
        metric_for_best_model="accuracy"
    )
    #Create a Trainer object to handle testing
    return Trainer(
        model=model,
        args=training_args,
        compute_metrics=lambda eval_pred: {
            "accuracy": accuracy_evaluation.compute(
                predictions=eval_pred.predictions.argmax(axis=-1), references=eval_pred.label_ids #Get the predicted class
            )["accuracy"]
        }
    )



if __name__ == "__main__":  # Use this script to test your model
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_bitfit", type=bool, default=False)
    args = parser.parse_args()
    model_name = "prajjwal1/bert-tiny"

    # Load IMDb dataset
    imdb = load_dataset("imdb")
    del imdb["train"]
    del imdb["unsupervised"]

    # Preprocess the dataset for the tester
    tokenizer = BertTokenizerFast.from_pretrained(model_name)
    imdb["test"] = preprocess_dataset(imdb["test"], tokenizer)

    #Load the correct model path based on whether BitFit was used or not
    model_path="checkpoints/best_model_with_bitfit" if args.use_bitfit else "checkpoints/best_model_without_bitfit"

    # Set up tester
    tester = init_tester(model_path)

    # Test
    results = tester.predict(imdb["test"])
    filename="test_results_with_bitfit.p" if args.use_bitfit else "test_results_without_bitfit.p"
    with open(filename, "wb") as f:
        pickle.dump(results, f)
