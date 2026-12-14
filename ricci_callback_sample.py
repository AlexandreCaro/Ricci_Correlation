import tensorflow as tf
import os
from tensorflow.keras.callbacks import Callback # type: ignore
import numpy as np
from sklearn.neighbors import NearestNeighbors
import networkx as nx
from scipy.spatial.distance import squareform, pdist
import time
from scipy.stats import pearsonr
from utils import corr_analysis_one, filter_

from sklearn.metrics import pairwise_distances as sk_pairwise_distances

os.environ["CUDA_VISIBLE_DEVICES"]="1"

BEGIN_TRAINING_TIME = time.time()

# Better than pdist?

def pairwise_distances(X):

    return sk_pairwise_distances(X.toarray())

class RicciFlowCallbackPars1(Callback):

    def __init__(self, x_test, sample_size, k=30, train_or_test = 'test', R_epoch=4, R_delta=0.05, R_jump = 10):
        super(RicciFlowCallbackPars1, self).__init__()
        test_indices = np.random.choice(len(x_test), size=sample_size, replace=False)
        self.x_test = x_test[test_indices]
        self.x_test_reshaped = self.x_test.reshape((self.x_test.shape[0], -1))
        self.k = k
        self.sample_size = sample_size
        self.ricci_coefficient = None
        self.scalar_curvs = []
        self.FR_curvs = []
        self.graph_times = []
        self.ricci_times = []
        self.train_or_test = train_or_test

        self.corr_list = []
        self.pval_list = []
        self.delta_corr = []

        self.R_epoch = R_epoch
        self.R_delta = R_delta
        self.epoch_end = None
        self.parameters_stop_time = 0

        self.epoch_criterion = None
        self.average_Ricci_stop = None
        self.val_acc_stop = None
        self.val_loss_stop = None
        self.acc_stop = None
        self.loss_stop = None
        self.is_attained = False

        # For the end epoch
        self.total_epochs = 0
        self.average_Ricci_end = 0
        self.acc_end = None
        self.loss_end = None
        self.val_acc_end = None
        self.val_loss_end = None
        self.parameters_end_time = 0

        self.time_per_action = {"kNN": [], "FormanCurv": [], "TotalGraph": [], "GeoD": [], "SubstractGeoD": [], "TotalRicciFlow": [], "TransformationEnd": [], "TotalTimeCallback": [], "num_calculated_epochs": 0}

        # for the jump method
        self.jump = R_jump

    def on_epoch_end(self, epoch, logs=None):

        if epoch % self.jump != 0 and (epoch+1) != self.total_epochs:
            return

        train_begin = time.time()

        self.total_epochs = self.params['epochs']

        layer_outputs = [layer.output for layer in self.model.layers]
        activation_model = tf.keras.Model(inputs=self.model.inputs, outputs = layer_outputs)
        activations = activation_model.predict(self.x_test)

        start_graph = time.time()

        gs1 = []
        neigh = NearestNeighbors(metric="euclidean", n_neighbors=self.k)

        # print("Neighbors", self.k)
        
        for activation in activations:
            # For Conv2D:
            activation = activation.reshape((activation.shape[0], -1))

            neigh.fit(activation)
            gs1.append(neigh.kneighbors_graph())

        neigh.fit(self.x_test_reshaped)
        g0 = neigh.kneighbors_graph()
        
        middle_graph = time.time()

        kNN_build_time = middle_graph - start_graph

        self.time_per_action["kNN"].append(kNN_build_time)

        # Compute the Forman-Ricci curvature

        F_n_list = []
        for graph in gs1:
        
            graph_i = nx.from_scipy_sparse_array(graph, create_using=nx.DiGraph)

            D = np.array([graph_i.degree(i) for i in graph_i.nodes])
            F_mat = 4 - D.reshape(-1, 1) - D.reshape(1, -1) + 4*self.k
            # print(F_mat)
            a_mat = nx.to_numpy_array(graph_i)
            F_mat[a_mat == 0] = 0
            F_n = np.sum(F_mat, axis=1)
            F_n_list.append(F_n)

        end_graph = time.time()

        formanCurvTime = end_graph - middle_graph

        self.time_per_action["FormanCurv"].append(formanCurvTime)

        total_graph_time = kNN_build_time + formanCurvTime

        self.time_per_action["TotalGraph"].append(total_graph_time)

        # Compute Ricci curvature
        ricci_time_begin = time.time()

        square_list = [pairwise_distances(g0)]

        for graph in gs1:
            square_list.append(pairwise_distances(graph))

        ricci_time_middle = time.time()

        geod_time = ricci_time_middle - ricci_time_begin

        self.time_per_action["GeoD"].append(geod_time)

        # Compute the geodesic distances
        Ric = []
        for i in range(1, len(square_list)):
            Ric.append(np.subtract(square_list[i], square_list[i-1]))

        sc = [np.apply_along_axis(lambda x: np.sum(x, axis=0, keepdims=True), 1, ric) for ric in Ric]

        ricci_time_end = time.time()

        substract_geod_time = ricci_time_end - ricci_time_middle

        self.time_per_action["SubstractGeoD"].append(substract_geod_time)

        total_ricci_flow = geod_time + substract_geod_time

        self.time_per_action["TotalRicciFlow"].append(total_ricci_flow)

        self.scalar_curvs.append(sc)
        self.FR_curvs.append(F_n_list)
        self.graph_times.append(end_graph - start_graph)
        self.ricci_times.append(ricci_time_end - ricci_time_begin)

        logs['graph_time'] = end_graph - start_graph
        logs['ricci_time'] = ricci_time_end - ricci_time_begin

        F_n = np.array(F_n_list)
        sc_array = np.array(sc)

        transformation_begin = time.time()

        fr_data = corr_analysis_one(F_n)
        sc_data = corr_analysis_one(sc_array.squeeze(axis=-1))

        mfr, msc = filter_(fr_data, sc_data)

        correlation, p_value = pearsonr(msc['ssr'], mfr['ssr'])
        self.corr_list.append(correlation)
        self.pval_list.append(p_value)

        print(f"\nRicci correlation {correlation}, p-value {p_value}\n")

        #print(f"Ricci correlation {correlation}, p-value {p_value}\n")

        print(f"Ricci Correlations: {self.corr_list}, p-values: {self.pval_list}\n")

        transformation_end = time.time()

        total_transformation = transformation_end - transformation_begin

        self.time_per_action["TransformationEnd"].append(total_transformation)
        self.time_per_action["num_calculated_epochs"] += 1

        total_time_callback = total_transformation + total_graph_time + total_ricci_flow

        self.time_per_action["TotalTimeCallback"].append(total_time_callback)

        print({key: val[-1] for key, val in self.time_per_action.items() if type(val) == list}, self.time_per_action["num_calculated_epochs"]) 

        if(len(self.corr_list) >= 2):
            self.delta_corr.append(self.corr_list[-1] - self.corr_list[-2])


        if(len(self.delta_corr) >= self.R_epoch):
            if(all(abs(dc) < self.R_delta for dc in self.delta_corr[-self.R_epoch:])):

                if self.is_attained == False:

                    self.epoch_criterion = epoch
                    self.val_acc_stop = logs.get('val_accuracy')
                    self.val_loss_stop = logs.get('val_loss')
                    self.acc_stop = logs.get('accuracy')
                    self.loss_stop = logs.get('loss')
                    self.epoch_end = epoch
                    self.average_Ricci_stop = sum(self.corr_list[-self.R_epoch:])/self.R_epoch
                    self.is_attained = True

                    train_stop = time.time()

                    print(f"Ricci Correlation: {self.corr_list}, p_value: {self.pval_list}")

                    self.parameters_stop_time = train_stop - BEGIN_TRAINING_TIME
                    self.model.stop_training = True

                    return

        if(epoch + 1 == self.total_epochs):

            self.acc_end = logs.get('accuracy')
            self.loss_end = logs.get('loss')
            self.val_acc_end = logs.get('val_accuracy')
            self.val_loss_end = logs.get('val_loss')

            self.average_Ricci_end = sum(self.corr_list[-self.R_epoch:])/self.R_epoch

            train_end = time.time()

            self.parameters_end_time = train_end - BEGIN_TRAINING_TIME
