"""
    Purpose:
        Utility to plot results of a simulation run

    Author:
        Francois Charette, Ph.D. & Jose Solomon, Ph.D.

    MiniAutonomous®
"""
import matplotlib.pyplot as plt
from typing import List


def training_results(model_name: str, training_history: List,
                     y_labels: list, save_plot:bool):
    """
        Plot the results of a simulation.

    Parameters
    ----------
    model_name: (str) model name
    training_history: (List) training results
    y_labels: (list) ground-truth labels
    save_plot: (bool) Flag to save the plot to files or not?
    """
    # Plot loss
    fig = plt.figure(figsize=(20, 10))
    axLoss = plt.subplot(2, 1, 1)
    plt.subplots_adjust(hspace=0.6)
    axLoss.plot(training_history[0], color='b', linestyle='-', linewidth=5)
    axLoss.plot(training_history[2], color='r', linestyle='--', linewidth=5)
    plt.title('Loss', fontsize=18)
    plt.xlabel('epoch', fontsize=16)
    plt.ylabel(y_labels[0], fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    # Add text with the last loss value to indicate the last values
    txtTrain = f'Last Training Loss => {training_history[0][-1]:0.6f}'
    txtVal = f'Last Validation Loss => {training_history[2][-1]:0.6f}'
    plt.annotate(f'{txtTrain}\n{txtVal}', xy=(0.6, 0.55),
                    xycoords='figure fraction')
    plt.legend(['train', 'validation'], loc='best')

    # Plot accuracy
    axAcc = plt.subplot(2, 1, 2)
    axAcc.plot(training_history[1], color='b', linestyle='-', linewidth=5)
    axAcc.plot(training_history[3], color='r', linestyle='--', linewidth=5)
    plt.title('Accuracy', fontsize=18)
    plt.xlabel('epoch', fontsize=16)
    plt.ylabel(y_labels[1], fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    # plt.ylim(0, 0.2)
    # Add text with the last loss value to indicate the last values
    txtTrain = f'Last Training Accuracy => {training_history[1][-1]:0.6f}'
    txtVal = f'Last Validation Accuracy => {training_history[3][-1]:0.6f}'
    plt.annotate(f'{txtTrain}\n{txtVal}', xy=(0.6, 0.125),
                    xycoords='figure fraction')
    plt.legend(['train', 'validation'], loc='best')
    if save_plot:
        fig.savefig(model_name+'_loss_and_accuracy.png')
    plt.show()
