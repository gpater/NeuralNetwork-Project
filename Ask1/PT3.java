import java.io.BufferedReader;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.Locale;

public class PT3 {
    
    // -- (1st Step)
    // Constants 
    public static final int d = 2; // Data dimension
    public static final int k = 4; // Number of categories
    public static final int h1 = 32; // Number of hidden units in the first (and only) hidden layer
    public static final int h2 = 32;
    public static final int h3 = 32;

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
    public double[][] W3 = new double[h2][h3]; // Weights for the third layer
    public double[][] W4 = new double[h3][k]; // Weights for the output layer
    public double[] b1 = new double[h1]; // Biases for the first layer
    public double[] b2 = new double[h2]; // Biases for the second layer
    public double[] b3 = new double[h3]; // Biases for the third layer
    public double[] b4 = new double[k]; // Biases for the output layer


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

        // 3rd Layer: Hidden 2 (h2) -> Hidden 3 (h3)
        for (int i = 0; i < h2; i++) {
            for (int j = 0; j < h3; j++) {
                W3[i][j] = Math.random() * 2.0 - 1.0;
            }
        }
        for (int j = 0; j < h3; j++) {
            b3[j] = Math.random() * 2.0 - 1.0;
        }

        // 4th Layer: Hidden 3 (h3) -> Output (k)
        for (int i = 0; i < h3; i++) {
            for (int j = 0; j < k; j++) {
                W4[i][j] = Math.random() * 2.0 - 1.0;
            }
        }
        for (int j = 0; j < k; j++) {
            b4[j] = Math.random() * 2.0 - 1.0;
        }

        return true;
    }

    // -- (4th Step)
    double [] u1 = new double[h1];
    double [] o1 = new double[h1];

    double [] u2 = new double[h2];
    double [] o2 = new double[h2]; 

    double [] u3 = new double[h3]; 
    double [] o3 = new double[h3]; 

    double [] u4 = new double[k]; 
    double [] o4 = new double[k]; 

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

        for (int i = 0; i < h1; i++){
            o1[i] = Math.tanh(u1[i]); // Hyperbolic tangent activation function
        }
        
        // 2nd layer (1st hidden layer -> 2nd hidden layer)
        for (int i = 0; i < h2; i++){
            u2[i] = b2[i];
            for (int j = 0; j < h1; j++){
                u2[i] += o1[j] * W2[j][i]; 
            }
        }

        for (int i = 0; i < h2; i++){
            o2[i] = Math.tanh(u2[i]); // Hyperbolic tangent activation function
        }


        // 3rd layer (2nd hidden layer -> 3rd hidden layer)
        for (int i = 0; i < h3; i++){
            u3[i] = b3[i];
            for (int j = 0; j < h2; j++){
                u3[i] += o2[j] * W3[j][i]; 
            }
        }

        for (int i = 0; i < h3; i++){
            o3[i] = Math.tanh(u3[i]); // Hyperbolic tangent activation function
        }

        // 4th layer (3rd hidden layer -> Output layer)
        for (int i = 0; i < k; i++){
            u4[i] = b4[i];
            for (int j = 0; j < h3; j++){
                u4[i] += o3[j] * W4[j][i]; 
            }
        }

        for (int i = 0; i < k; i++){
            o4[i] = sigmoid(u4[i]); 
        }
    }

    double[] delta1Array = new double[h1];
    double [] delta2Array = new double[h2];
    double[] delta3Array = new double[h3];
    double[] delta4Array = new double[k];

    double[][] dW1 = new double[d][h1];
    double[][] dW2 = new double[h1][h2];
    double[][] dW3 = new double[h2][h3];
    double[][] dW4 = new double[h3][k];

    double[] db1 = new double[h1];
    double[] db2 = new double[h2];
    double[] db3 = new double[h3];
    double[] db4 = new double[k];

    public void backwardPass(double[] x, double[] y){
        
        for (int i = 0; i < k; i++){
            delta4Array[i] = (o4[i] - y[i]) * o4[i] * (1 - o4[i]); 
        }

        for (int i = 0; i < k; i++) {
            db4[i] += delta4Array[i]; // Προσθέτουμε την κλίση του bias b4
            for (int j = 0; j < h3; j++) {
                dW4[j][i] += o3[j] * delta4Array[i]; // Είσοδος (o3[j]) * Σφάλμα (delta4Array[i])
            }
        }

        for (int i = 0; i < h3; i++){
            delta3Array[i] = 0.0;
            for (int j = 0; j < k; j++){
                delta3Array[i] += delta4Array[j] * W4[i][j]; 
            }
            delta3Array[i] *= (1 - o3[i] * o3[i]); 
        }

        for(int i = 0; i < h3; i++) {
            db3[i] += delta3Array[i]; // Προσθέτουμε την κλίση του bias b3
            for (int j = 0; j < h2; j++) {
                dW3[j][i] += o2[j] * delta3Array[i]; // Είσοδος (o2[j]) * Σφάλμα (delta3Array[i])
            }
        }

        for (int i = 0; i < h2; i++){
            delta2Array[i] = 0.0;
            for (int j = 0; j < h3; j++){
                delta2Array[i] += delta3Array[j] * W3[i][j]; 
            }
            delta2Array[i] *= (1 - o2[i] * o2[i]); 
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
            delta1Array[i] *= (1 - o1[i] * o1[i]); 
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
            for (int j = 0; j < h3; j++) {
                dW3[i][j] = 0.0;
            }
        }

        for (int i = 0; i < h3; i++) {
            for (int j = 0; j < k; j++) {
                dW4[i][j] = 0.0;
            }
        }

        for (int i = 0; i < h1; i++) {
            db1[i] = 0.0;
        }

        for (int i = 0; i < h2; i++) {
            db2[i] = 0.0;
        }   
        for (int i = 0; i < h3; i++) {
            db3[i] = 0.0;
        }

        for (int i = 0; i < k; i++) {
            db4[i] = 0.0;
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

        for (int i = 0; i < h3; i++) {
            for (int j = 0; j < k; j++) {
                W4[i][j] -= learningRate * dW4[i][j];
            }
        }

        for (int i = 0; i < h1; i++) {
            b1[i] -= learningRate * db1[i];
        }
        
        for (int i = 0; i < h2; i++) {
            b2[i] -= learningRate * db2[i];
        }

        for (int i = 0; i < h3; i++) {
            b3[i] -= learningRate * db3[i];
        }

        for (int i = 0; i < k; i++) {
            b4[i] -= learningRate * db4[i];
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
                    currentError += 0.5 * Math.pow((o4[j] - trainY[i][j]), 2); 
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

    public double evaluate() {
        int correct = 0;

        try (PrintWriter pw = new PrintWriter(new FileWriter("best_test_results.csv"))) {
            pw.println("x1,x2,correct");

            for (int i = 0; i < testDataCount; i++) {
                forwardPass(testX[i]);

                int predictedCategory = 0;
                double maxValue = o4[0];
                for (int j = 1; j < k; j++) {
                    if (o4[j] > maxValue) {
                        maxValue = o4[j];
                        predictedCategory = j;
                    }
                }

                int isCorrect = (testY[i][predictedCategory] == 1.0) ? 1 : 0;
                if (isCorrect == 1) {
                    correct++;
                }

                // Locale.US για να βάζει τελεία (.) στους δεκαδικούς και όχι κόμμα
                pw.printf(Locale.US, "%.6f,%.6f,%d%n", testX[i][0], testX[i][1], isCorrect);
            }
        } catch (IOException e) {
            e.printStackTrace();
        }

        return (double) correct / testDataCount;
    }

    public static void main(String[] args) {
        PT3 mlp = new PT3();
        mlp.loadData("classification_8000.txt");
        mlp.initializeWeightsAndBiases();
        mlp.train(5000, 2000, 0.01, 100, 0.0001);
        double accuracy = mlp.evaluate();
        System.out.printf("Test Accuracy: %.2f%%%n", accuracy * 100.0);

    }
}    
