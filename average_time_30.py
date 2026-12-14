import numpy as np
import json
import os, csv
import tensorflow as tf
import traceback

from train_template import train_mnist

#os.environ["CUDA_VISIBLE_DEVICES"]="1"

gpus = tf.config.list_physical_devices('GPU')
print(f"Total gpus detected {len(gpus)}")

def trial_config_mnist(R_EPOCH, R_DELTA, R_GAP):

    CSV_FILE = f"./data_csv/mnist_average_optimized_FR_random_3%.csv"

    print(f"R_epoch: {R_EPOCH}, R_DELTA: {R_DELTA}, R_GAP: {R_GAP}")

    if not os.path.isfile(CSV_FILE):
        with open(CSV_FILE, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
            "R_epoch", "R_delta", "R_gap", "perc_data",
            "kNN", "FormanCurv", "TotalGraph", "GeoD",
            "SubstractGeoD", "TotalRicciFlow", "TransformationEnd", "TotalTimeCallback",
            "num_calculated_epochs", "std_kNN", "std_FormanCurv", "std_TotalGraph", "std_GeoD",
            "std_SubstractGeoD", "std_TotalRicciFlow", "std_TransformationEnd", "std_TotalTimeCallback",
            "avg_acc_stop", "avg_loss_stop", "avg_epoch_stop",
            "std_acc_stop", "std_loss_stop", "std_epoch_stop",
            "successful_experiments"
        ])

    N_EPOCHS = 300
    N_EXPERIMENTS = 30

    perc_data = '3%_random'
    
    # Lists to accumulate timing data across all epochs of all experiments
    all_kNN = list()
    all_FormanCurv = list()
    all_TotalGraph = list()
    all_GeoD = list()
    all_SubstractGeoD = list()
    all_TotalRicciFlow = list()
    all_TransformationEnd = list()
    all_TotalTimeCallback = list()
    
    # Lists to accumulate final metrics across all experiments
    all_val_acc_stop = list()
    all_val_loss_stop = list()
    all_epoch_stop = list()
    
    total_calculated_epochs = 0

    configurations = {"N_EPOCHS": N_EPOCHS, "R_EPOCH": R_EPOCH, "R_DELTA": R_DELTA, "R_GAP": R_GAP}

    successful_exps = 0

    # Run 30 experiments
    for exp_num in range(N_EXPERIMENTS):
        print(f"\n{'='*50}")
        print(f"Running Experiment {exp_num + 1}/{N_EXPERIMENTS}, with {R_EPOCH} - {R_DELTA} - {R_GAP} parameters")
        print(f"{'='*50}")
        
        try:
            resultats = train_mnist(configurations)

            time_per_action = resultats["time_per_action"]

            # Extend lists with timing data from this experiment
            all_kNN.extend(time_per_action["kNN"])
            all_FormanCurv.extend(time_per_action["FormanCurv"])
            all_TotalGraph.extend(time_per_action["TotalGraph"])
            all_GeoD.extend(time_per_action["GeoD"])
            all_SubstractGeoD.extend(time_per_action["SubstractGeoD"])
            all_TotalRicciFlow.extend(time_per_action["TotalRicciFlow"])
            all_TransformationEnd.extend(time_per_action["TransformationEnd"])
            all_TotalTimeCallback.extend(time_per_action["TotalTimeCallback"])
            
            total_calculated_epochs += time_per_action["num_calculated_epochs"]

            # Collect final metrics from this experiment
            all_val_acc_stop.append(resultats["val_acc_stop"])
            all_val_loss_stop.append(resultats["val_loss_stop"])
            all_epoch_stop.append(resultats["epoch_criterion"])

            successful_exps += 1
            
            print(f"Experiment {exp_num + 1} completed successfully")
            print(f"Val Acc: {resultats['val_acc_stop']:.4f}, Val Loss: {resultats['val_loss_stop']:.4f}, Epoch Stop: {resultats['epoch_criterion']}")

        except Exception as e:
            print(f"Error at trial {exp_num} ({type(e).__name__}): {e}")
            traceback.print_exc()
    
    print(f"\n{'='*50}")
    print(f"Completed {successful_exps}/{N_EXPERIMENTS} experiments successfully")
    print(f"{'='*50}\n")
    
    # Calculate averages across all timing data
    avg_kNN = sum(all_kNN)/len(all_kNN) if all_kNN else 0
    avg_FormanCurv = sum(all_FormanCurv)/len(all_FormanCurv) if all_FormanCurv else 0
    avg_TotalGraph = sum(all_TotalGraph)/len(all_TotalGraph) if all_TotalGraph else 0
    avg_GeoD = sum(all_GeoD)/len(all_GeoD) if all_GeoD else 0
    avg_SubstractGeoD = sum(all_SubstractGeoD)/len(all_SubstractGeoD) if all_SubstractGeoD else 0
    avg_TotalRicciFlow = sum(all_TotalRicciFlow)/len(all_TotalRicciFlow) if all_TotalRicciFlow else 0
    avg_TransformationEnd = sum(all_TransformationEnd)/len(all_TransformationEnd) if all_TransformationEnd else 0
    avg_TotalTimeCallback = sum(all_TotalTimeCallback)/len(all_TotalTimeCallback) if all_TotalTimeCallback else 0

    # Calculate averages of final metrics across experiments
    avg_val_acc_stop = sum(all_val_acc_stop)/len(all_val_acc_stop) if all_val_acc_stop else 0
    avg_val_loss_stop = sum(all_val_loss_stop)/len(all_val_loss_stop) if all_val_loss_stop else 0
    avg_epoch_stop = sum(all_epoch_stop)/len(all_epoch_stop) if all_epoch_stop else 0

    # Calculate standard deviations for timing data
    std_kNN = np.std(np.array(all_kNN), dtype=np.float64)
    std_FormanCurv = np.std(np.array(all_FormanCurv), dtype=np.float64)
    std_TotalGraph = np.std(np.array(all_TotalGraph), dtype=np.float64)
    std_GeoD = np.std(np.array(all_GeoD), dtype=np.float64)
    std_SubstractGeoD = np.std(np.array(all_SubstractGeoD), dtype=np.float64)
    std_TotalRicciFlow = np.std(np.array(all_TotalRicciFlow), dtype=np.float64)
    std_TransformationEnd = np.std(np.array(all_TransformationEnd), dtype=np.float64)
    std_TotalTimeCallback = np.std(np.array(all_TotalTimeCallback), dtype=np.float64)

    # Calculate standard deviations for final metrics
    std_val_acc_stop = np.std(np.array(all_val_acc_stop), dtype=np.float64) if all_val_acc_stop else 0
    std_val_loss_stop = np.std(np.array(all_val_loss_stop), dtype=np.float64) if all_val_loss_stop else 0
    std_epoch_stop = np.std(np.array(all_epoch_stop), dtype=np.float64) if all_epoch_stop else 0

    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS ACROSS ALL EXPERIMENTS")
    print("="*60)
    print(f"Successful Experiments: {successful_exps}/{N_EXPERIMENTS}")
    print(f"\nFinal Metrics (averaged across {successful_exps} experiments):")
    print(f"  Average Val Accuracy: {avg_val_acc_stop:.4f} ± {std_val_acc_stop:.4f}")
    print(f"  Average Val Loss: {avg_val_loss_stop:.4f} ± {std_val_loss_stop:.4f}")
    print(f"  Average Epoch Stop: {avg_epoch_stop:.2f} ± {std_epoch_stop:.2f}")
    print("="*60 + "\n")

    with open(CSV_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            R_EPOCH, R_DELTA, R_GAP, perc_data,
            avg_kNN, avg_FormanCurv, avg_TotalGraph, avg_GeoD,
            avg_SubstractGeoD, avg_TotalRicciFlow, avg_TransformationEnd, avg_TotalTimeCallback, 
            total_calculated_epochs, std_kNN, std_FormanCurv, std_TotalGraph, std_GeoD, 
            std_SubstractGeoD, std_TotalRicciFlow, std_TransformationEnd, std_TotalTimeCallback,
            avg_val_acc_stop, avg_val_loss_stop, avg_epoch_stop,
            std_val_acc_stop, std_val_loss_stop, std_epoch_stop,
            successful_exps
        ])

def trial_config_mnist_sample(R_EPOCH, R_DELTA, R_GAP, sample_perc, sample_size):

    CSV_FILE = f"./data_csv/mnist_average_optimized_FR_random_global_set.csv"

    print(f"R_epoch: {R_EPOCH}, R_DELTA: {R_DELTA}, R_GAP: {R_GAP}")

    if not os.path.isfile(CSV_FILE):
        with open(CSV_FILE, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
            "R_epoch", "R_delta", "R_gap", "perc_data",
            "avg_acc_stop", "avg_loss_stop", "avg_epoch_stop",
            "std_acc_stop", "std_loss_stop", "std_epoch_stop", "TotalTimeCallback", "std_TotalTimeCallback",
            "kNN", "FormanCurv", "TotalGraph", "GeoD",
            "SubstractGeoD", "TotalRicciFlow", "TransformationEnd",
            "num_calculated_epochs", "std_kNN", "std_FormanCurv", "std_TotalGraph", "std_GeoD",
            "std_SubstractGeoD", "std_TotalRicciFlow", "std_TransformationEnd",
            "successful_experiments"
        ])
            
    CSV_FILE_EXPS = f"./data_csv/mnist_experiments_global_set_{sample_perc}%.csv"
            
    if not os.path.isfile(CSV_FILE_EXPS):
        with open(CSV_FILE_EXPS, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
            "R_epoch", "R_delta", "R_gap", "perc_data",
            "acc_stop", "loss_stop", "val_acc_stop", "val_loss_stop", "epoch_stop",
            "time_stop"
        ])

    N_EPOCHS = 300
    N_EXPERIMENTS = 30

    perc_data = f'{sample_perc}%_random'
    
    # Lists to accumulate timing data across all epochs of all experiments
    all_kNN = list()
    all_FormanCurv = list()
    all_TotalGraph = list()
    all_GeoD = list()
    all_SubstractGeoD = list()
    all_TotalRicciFlow = list()
    all_TransformationEnd = list()
    all_TotalTimeCallback = list()
    
    # Lists to accumulate final metrics across all experiments
    all_val_acc_stop = list()
    all_val_loss_stop = list()
    all_epoch_stop = list()
    
    total_calculated_epochs = 0

    configurations = {"N_EPOCHS": N_EPOCHS, "R_EPOCH": R_EPOCH, "R_DELTA": R_DELTA, "R_GAP": R_GAP, "SAMPLE_SIZE": sample_size}

    successful_exps = 0

    # Run 30 experiments
    for exp_num in range(N_EXPERIMENTS):
        print(f"\n{'='*50}")
        print(f"Running Experiment {exp_num + 1}/{N_EXPERIMENTS}, with {R_EPOCH} - {R_DELTA} - {R_GAP} - {sample_size} parameters")
        print(f"{'='*50}")
        
        try:
            resultats = train_mnist(configurations)

            time_per_action = resultats["time_per_action"]

            # Extend lists with timing data from this experiment
            all_kNN.extend(time_per_action["kNN"])
            all_FormanCurv.extend(time_per_action["FormanCurv"])
            all_TotalGraph.extend(time_per_action["TotalGraph"])
            all_GeoD.extend(time_per_action["GeoD"])
            all_SubstractGeoD.extend(time_per_action["SubstractGeoD"])
            all_TotalRicciFlow.extend(time_per_action["TotalRicciFlow"])
            all_TransformationEnd.extend(time_per_action["TransformationEnd"])
            all_TotalTimeCallback.extend(time_per_action["TotalTimeCallback"])
            
            total_calculated_epochs += time_per_action["num_calculated_epochs"]

            # Collect final metrics from this experiment
            all_val_acc_stop.append(resultats["val_acc_stop"])
            all_val_loss_stop.append(resultats["val_loss_stop"])
            all_epoch_stop.append(resultats["epoch_criterion"])

            successful_exps += 1

            with open(CSV_FILE_EXPS, mode = 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    configurations["R_EPOCH"], configurations["R_DELTA"], configurations["R_GAP"], configurations["SAMPLE_SIZE"],
                    resultats["acc_stop"], resultats["loss_stop"], resultats["val_acc_stop"], resultats["val_loss_stop"], resultats["epoch_criterion"],
                    resultats["time_stop"]
                ])
            
            print(f"Experiment {exp_num + 1} completed successfully")
            print(f"Val Acc: {resultats['val_acc_stop']:.4f}, Val Loss: {resultats['val_loss_stop']:.4f}, Epoch Stop: {resultats['epoch_criterion']}")

        except Exception as e:
            print(f"Error at trial {exp_num} ({type(e).__name__}): {e}")
            traceback.print_exc()
    
    print(f"\n{'='*50}")
    print(f"Completed {successful_exps}/{N_EXPERIMENTS} experiments successfully")
    print(f"{'='*50}\n")
    
    # Calculate averages across all timing data
    avg_kNN = sum(all_kNN)/len(all_kNN) if all_kNN else 0
    avg_FormanCurv = sum(all_FormanCurv)/len(all_FormanCurv) if all_FormanCurv else 0
    avg_TotalGraph = sum(all_TotalGraph)/len(all_TotalGraph) if all_TotalGraph else 0
    avg_GeoD = sum(all_GeoD)/len(all_GeoD) if all_GeoD else 0
    avg_SubstractGeoD = sum(all_SubstractGeoD)/len(all_SubstractGeoD) if all_SubstractGeoD else 0
    avg_TotalRicciFlow = sum(all_TotalRicciFlow)/len(all_TotalRicciFlow) if all_TotalRicciFlow else 0
    avg_TransformationEnd = sum(all_TransformationEnd)/len(all_TransformationEnd) if all_TransformationEnd else 0
    avg_TotalTimeCallback = sum(all_TotalTimeCallback)/len(all_TotalTimeCallback) if all_TotalTimeCallback else 0

    # Calculate averages of final metrics across experiments
    avg_val_acc_stop = sum(all_val_acc_stop)/len(all_val_acc_stop) if all_val_acc_stop else 0
    avg_val_loss_stop = sum(all_val_loss_stop)/len(all_val_loss_stop) if all_val_loss_stop else 0
    avg_epoch_stop = sum(all_epoch_stop)/len(all_epoch_stop) if all_epoch_stop else 0

    # Calculate standard deviations for timing data
    std_kNN = np.std(np.array(all_kNN), dtype=np.float64)
    std_FormanCurv = np.std(np.array(all_FormanCurv), dtype=np.float64)
    std_TotalGraph = np.std(np.array(all_TotalGraph), dtype=np.float64)
    std_GeoD = np.std(np.array(all_GeoD), dtype=np.float64)
    std_SubstractGeoD = np.std(np.array(all_SubstractGeoD), dtype=np.float64)
    std_TotalRicciFlow = np.std(np.array(all_TotalRicciFlow), dtype=np.float64)
    std_TransformationEnd = np.std(np.array(all_TransformationEnd), dtype=np.float64)
    std_TotalTimeCallback = np.std(np.array(all_TotalTimeCallback), dtype=np.float64)

    # Calculate standard deviations for final metrics
    std_val_acc_stop = np.std(np.array(all_val_acc_stop), dtype=np.float64) if all_val_acc_stop else 0
    std_val_loss_stop = np.std(np.array(all_val_loss_stop), dtype=np.float64) if all_val_loss_stop else 0
    std_epoch_stop = np.std(np.array(all_epoch_stop), dtype=np.float64) if all_epoch_stop else 0

    total_calculated_epochs /= successful_exps

    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS ACROSS ALL EXPERIMENTS")
    print("="*60)
    print(f"Successful Experiments: {successful_exps}/{N_EXPERIMENTS}")
    print(f"\nFinal Metrics (averaged across {successful_exps} experiments):")
    print(f"  Average Val Accuracy: {avg_val_acc_stop:.4f} ± {std_val_acc_stop:.4f}")
    print(f"  Average Val Loss: {avg_val_loss_stop:.4f} ± {std_val_loss_stop:.4f}")
    print(f"  Average Epoch Stop: {avg_epoch_stop:.2f} ± {std_epoch_stop:.2f}")
    print("="*60 + "\n")

    with open(CSV_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            R_EPOCH, R_DELTA, R_GAP, perc_data,
            avg_val_acc_stop, avg_val_loss_stop, avg_epoch_stop,
            std_val_acc_stop, std_val_loss_stop, std_epoch_stop,
            avg_TotalTimeCallback,  std_TotalTimeCallback,
            avg_kNN, avg_FormanCurv, avg_TotalGraph, avg_GeoD,
            avg_SubstractGeoD, avg_TotalRicciFlow, avg_TransformationEnd, 
            total_calculated_epochs, std_kNN, std_FormanCurv, std_TotalGraph, std_GeoD, 
            std_SubstractGeoD, std_TotalRicciFlow, std_TransformationEnd,
            successful_exps
        ])

if __name__ == '__main__':
    trial_config_mnist_sample(4, 0.05, 10, 10, 1000)
