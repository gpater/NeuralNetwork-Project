import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;

public class PT2 {
    
    // -- (1st Step)
    // Constants 
    public static final int d = 2; // Data dimension
    public static final int k = 4; // Number of categories
    public static final int h1 = 32; // Number of hidden units in the first (and only) hidden layer
    public static final int h2 = 32; // Number of hidden units in the second hidden layer

    // -- (2nd Step and 3rd Step)
    // Number of training and testing data points 
    public static final int trainDataCount = 4000;
    public static final int testDataCount = 4000; 
    
    // Data arrays
    public double[][] trainX = new double[trainDataCount][d]; // Train data array
    public double[][] trainY = new double[trainDataCount][k]; // Train output array (one-hot encoded)
    //public int[] trainLabels = new int[trainDataCount]; // Train labels array (not used in this implementation)

    public double[][] testX = new double[testDataCount][d]; // Test data array
    public double[][] testY = new double[testDataCount][k]; // Test output array (one-hot encoded)
    //public int[] testLabels = new int[testDataCount]; // Test labels array (not used in this implementation)

    // Weights and biases
    public double[][] W1 = new double[d][h1]; // Weights for the first layer 
    public double[][] W2 = new double[h1][h2]; // Weights for the second layer
    public double[][] W3 = new double[h2][k];
    public double[] b1 = new double[h1]; // Biases for the first layer
    public double[] b2 = new double[h2]; // Biases for the second layer
    public double[] b3 = new double[k]; // Biases for the output layer


    public boolean loadData(String filename) {
        try{
            
            BufferedReader br = new BufferedReader(new FileReader(filename));
            String line;
            int count = 0;
            double x1 = 0, x2 = 0; // Initialize variables to hold the data values
            int category;

            while ((line = br.readLine()) != null) {
                // Split the line into parts based on whitespace
                String[] parts = line.trim().split("\\s+");

                // Get the data values (assuming the first two parts are the data values)
                x1 = Double.parseDouble(parts[0]);
                x2 = Double.parseDouble(parts[1]);
                category = Integer.parseInt(parts[2]);

                // Store the data values in the trainX array
                if (count < trainDataCount){
                    trainX[count][0] = x1;
                    trainX[count][1] = x2;
                    trainY[count][category-1] = 1.0; // One-hot encoding
                    //trainLabels[count] = category;
                }

                else if (count >= trainDataCount && count < trainDataCount + testDataCount){
                    int testIndex = count - trainDataCount;
                    testX[testIndex][0] = x1;
                    testX[testIndex][1] = x2;
                    testY[testIndex][category-1] = 1.0; // One-hot encoding
                    //testLabels[testIndex] = category;
                }
                count++;                 
            }

            return true;

        } catch (IOException e) {
            e.printStackTrace();
            return false;
        }
    }

   public boolean initializeWeightsAndBiases() {
        // 1st Layer: Input (d) -> Hidden 1 (h1)
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < h1; j++) {
                W1[i][j] = Math.random() * 2.0 - 1.0;
            }
        }
        for (int j = 0; j < h1; j++) {
            b1[j] = Math.random() * 2.0 - 1.0;
        }

        // 2nd Layer: Hidden 1 (h1) -> Hidden 2 (h2)
        for (int i = 0; i < h1; i++) {
            for (int j = 0; j < h2; j++) {
                W2[i][j] = Math.random() * 2.0 - 1.0;
            }
        }
        for (int j = 0; j < h2; j++) {
            b2[j] = Math.random() * 2.0 - 1.0;
        }

        // 3rd Layer: Hidden 2 (h2) -> Output (k)
        for (int i = 0; i < h2; i++) {
            for (int j = 0; j < k; j++) {
                W3[i][j] = Math.random() * 2.0 - 1.0;
            }
        }
        for (int j = 0; j < k; j++) {
            b3[j] = Math.random() * 2.0 - 1.0;
        }

        return true;
    }

    // -- (4th Step)
    double [] u1 = new double[h1];
    double [] o1 = new double[h1];

    double [] u2 = new double[h2];
    double [] o2 = new double[h2]; 

    double [] u3 = new double[k]; 
    double [] o3 = new double[k]; 

    public static double sigmoid(double u) {
        return 1.0 / (1.0 + Math.exp(-u));
    }

    // Implement the forward pass function
    public void forwardPass(double[] x) {
        
        // 1st layer (Input -> 1st hidden layer)
        for (int i = 0; i < h1; i++){
            u1[i] = b1[i];
            for (int j = 0; j < d; j++){
                u1[i] += x[j] * W1[j][i]; 
            }
        }

        // Apply the activation function (relu)
        for (int i = 0; i < h1; i++){
            o1[i] = Math.max(u1[i], 0); 
        }
        
        // 2nd layer (1st hidden layer -> 2nd hidden layer)
        for (int i = 0; i < h2; i++){
            u2[i] = b2[i];
            for (int j = 0; j < h1; j++){
                u2[i] += o1[j] * W2[j][i]; 
            }
        }

        // Apply the activation function (relu)
        for (int i = 0; i < h2; i++){
            o2[i] = Math.max(u2[i], 0); 
        }


        // 3rd layer (2nd hidden layer -> Output layer)
        for (int i = 0; i < k; i++){
            u3[i] = b3[i];
            for (int j = 0; j < h2; j++){
                u3[i] += o2[j] * W3[j][i]; 
            }
        }

        for (int i = 0; i < k; i++){
            o3[i] = sigmoid(u3[i]); 
        }
    }

    double[] delta1Array = new double[h1];
    double [] delta2Array = new double[h2];
    double[] delta3Array = new double[k];

    double[][] dW1 = new double[d][h1];
    double[][] dW2 = new double[h1][h2];
    double[][] dW3 = new double[h2][k];

    double[] db1 = new double[h1];
    double[] db2 = new double[h2];
    double[] db3 = new double[k];

    public void backwardPass(double[] x, double[] y){
        for (int i = 0; i < k; i++){
            delta3Array[i] = (o3[i] - y[i]) * o3[i] * (1 - o3[i]); 
        }

        for (int i = 0; i < k; i++) {
            db3[i] += delta3Array[i]; // Προσθέτουμε την κλίση του bias b3
            for (int j = 0; j < h2; j++) {
                dW3[j][i] += o2[j] * delta3Array[i]; // Είσοδος (o2[j]) * Σφάλμα (delta3Array[i])
            }
        }

        for (int i = 0; i < h2; i++){
            delta2Array[i] = 0.0;
            for (int j = 0; j < k; j++){
                delta2Array[i] += delta3Array[j] * W3[i][j]; 
            }
            delta2Array[i] *= (u2[i] > 0.0) ? 1.0 : 0.0;
        }

        for (int i = 0; i < h2; i++) {
            db2[i] += delta2Array[i]; // Προσθέτουμε την κλίση του bias b2
            for (int j = 0; j < h1; j++) {
                dW2[j][i] += o1[j] * delta2Array[i]; // Είσοδος (o1[j]) * Σφάλμα (delta2Array[i])
            }
        }

        for(int i = 0; i < h1; i++){
            delta1Array[i] = 0.0;
            for (int j = 0; j < h2 ; j++) {
                delta1Array[i] += delta2Array[j] * W2[i][j]; 
            }
            delta1Array[i] *= (u1[i] > 0.0) ? 1.0 : 0.0; 
        }

        for (int i = 0; i < h1; i++) {
            db1[i] += delta1Array[i]; // Προσθέτουμε την κλίση του bias b1
            for (int j = 0; j < d; j++) {
                dW1[j][i] += x[j] * delta1Array[i]; // Είσοδος (x[j]) * Σφάλμα (delta1Array[i])
            }
        }
    }

    public void resetGradients() {
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < h1; j++) {
                dW1[i][j] = 0.0;
            }
        }

        for (int i = 0; i < h1; i++) {
            for (int j = 0; j < h2; j++) {
                dW2[i][j] = 0.0;
            }
        }

        for (int i = 0; i < h2; i++) {
            for (int j = 0; j < k; j++) {
                dW3[i][j] = 0.0;
            }
        }

        for (int i = 0; i < h1; i++) {
            db1[i] = 0.0;
        }

        for (int i = 0; i < h2; i++) {
            db2[i] = 0.0;
        }   
        for (int i = 0; i < k; i++) {
            db3[i] = 0.0;
        }
    }

    public void updateWeights(double learningRate) {
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < h1; j++) {
                W1[i][j] -= learningRate * dW1[i][j];
            }
        }

        for (int i = 0; i < h1; i++) {
            for (int j = 0; j < h2; j++) {
                W2[i][j] -= learningRate * dW2[i][j];
            }
        }

        for (int i = 0; i < h2; i++) {
            for (int j = 0; j < k; j++) {
                W3[i][j] -= learningRate * dW3[i][j];
            }
        }

        for (int i = 0; i < h1; i++) {
            b1[i] -= learningRate * db1[i];
        }
        
        for (int i = 0; i < h2; i++) {
            b2[i] -= learningRate * db2[i];
        }

        for (int i = 0; i < k; i++) {
            b3[i] -= learningRate * db3[i];
        }
    }

    public void train(int maxEpochs, int minEpochs, double learningRate, int batchSize, double threshold) {
        
        double previousError = Double.MAX_VALUE; // Initialize previous error to a large value
        
        if (minEpochs > maxEpochs || minEpochs<2000) {
            System.out.println("Error: minEpochs's value is INVALID");
            return;
        }
        
        for (int epoch = 0; epoch < maxEpochs; epoch++) {
            resetGradients();
            double currentError = 0.0;
            
            for (int i = 0; i < trainDataCount; i++) {
                
                forwardPass(trainX[i]);
                
                for (int j = 0; j < k; j++) {
                    currentError += 0.5 * Math.pow((o3[j] - trainY[i][j]), 2); 
                }
                backwardPass(trainX[i], trainY[i]);

                if ((i + 1) % batchSize == 0 || i == trainDataCount - 1) {
                    updateWeights(learningRate);
                    resetGradients();
                }
            }

            if (epoch % 50 == 0) {
                System.out.printf("Epoch %d | Error: %.3f | Test Accuracy: %.2f%%%n", epoch, currentError, evaluate() * 100.0);
            }
            
            if(epoch >= minEpochs && Math.abs(previousError - currentError) < threshold) {
                System.out.println("Training stopped at epoch " + epoch + " due to convergence.");
                break;
            }
            previousError = currentError;
        }
    }

    public double evaluate(){
        int correct = 0;
        double successRate = 0.0;

        for(int i = 0; i < testDataCount; i++){
            
            forwardPass(testX[i]);
            int predictedCategory = 0;
            double maxValue = o3[0];

            for(int j = 1; j < k; j++){
                if(o3[j] > maxValue){
                    maxValue = o3[j];
                    predictedCategory = j;
                }
            }

            if(testY[i][predictedCategory] == 1.0){
                correct++;
            }
        }

        successRate = (double) correct / testDataCount ;
        return successRate;

    }

    public static void main(String[] args) {
        PT2 mlp = new PT2();
        mlp.loadData("classification_8000.txt");
        mlp.initializeWeightsAndBiases();
        mlp.train(5000, 2000, 0.002, 100, 0.0001);
        double accuracy = mlp.evaluate();
        System.out.printf("Test Accuracy: %.2f%%%n", accuracy * 100.0);

    }
}    
