"""
Main Training Script
Entry point for training neural networks with command-line arguments
"""

import argparse


def parse_arguments():
    """
    Parse command-line arguments.

    TODO: Implement argparse with the following arguments:
    - dataset: 'mnist' or 'fashion_mnist'
    - epochs: Number of training epochs
    - batch_size: Mini-batch size
    - loss: Loss function ('cross_entropy', 'mse')
    - optimizer: 'sgd', 'momentum', 'nag', 'rmsprop'
    - learning_rate: Learning rate for optimizer
    - weight-decay: weight decay for L2 regularization
    - num_layers: Number of hidden layers
    - hiddenn-size: Number of neurons in hidden layers
    - activation: Activation function ('relu', 'sigmoid', 'tanh')
    - weight_init: Weight initialization method
    - wandb_project: W&B project name

    - model_save_path: Path to save trained model (do not give absolute path, rather provide relative path)
    """
    parser = argparse.ArgumentParser(description="Train a neural network")

    return parser.parse_args()


def main():
    """
    Main training function.
    """
    args = parse_arguments()

    print("Training complete!")


if __name__ == "__main__":
    main()
