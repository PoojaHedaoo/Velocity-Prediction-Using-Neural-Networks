# from network import NeuralNetwork
import numpy as np

import ast

class NeuralNetHolder:

 

    def __init__(self):

        # super().__init__()
        # input_size = 2
        # hidden_size = 2
        # output_size = 2

        self.weights_input_hidden = [[0.45740161, 0.69465042],
                                     [0.30101338, 0.75119329]]

        self.weights_hidden_output = [[0.21135116, 0.07347803],
                                   [0.70769606, 0.32753775]]
        
        # self.bias_hidden = np.zeros((1, hidden_size))

        # self.bias_output = np.zeros((1, output_size))

        self.max_x1=896.0615201
        self.min_x1=-809.7791427
        self.max_x2=1114.86996
        self.min_x2=65.50009312
        self.max_y1=8.0
        self.min_y1=-7.962601869
        self.max_y2=7.156757322
        self.min_y2=-7.122483263

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    
    def forward(self, input_row):
        # Forward pass
        self.hidden_layer_input = np.dot(input_row, self.weights_input_hidden) 
        self.hidden_layer_output = NeuralNetHolder.sigmoid(self.hidden_layer_input) 
        self.output_layer_input = np.dot(self.hidden_layer_output, self.weights_hidden_output) 
        self.predicted_output = NeuralNetHolder.sigmoid(self.output_layer_input) 
        return self.predicted_output
    

    def predict(self, input_row):

        input_row = ast.literal_eval(input_row)
        input1 = (input_row[0] - self.min_x1)/(self.max_x1 - self.min_x1)
        input2 = (input_row[1] - self.min_x2)/(self.max_x2 - self.min_x2)
        input_a = [input1, input2]
        output = self.forward(input_a)
        output1 = output[0] * (self.max_y1 - self.min_y1) + self.min_y1
        output2 = output[1] * (self.max_y2 - self.min_y2) + self.min_y2
        outputs = [output1, output2]
        return outputs