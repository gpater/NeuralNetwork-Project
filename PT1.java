import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;

public class PT1 {
    
    // -- (1st Step)
    // Constants 
    public static final int d = 2; // Data dimension
    public static final int k = 4; // Number of categories
    public static final int h1 = 16; // Number of hidden units in the first (and only) hidden layer
    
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
    public double[][] W2 = new double[h1][k]; // Weights for the second layer (output layer)
    public double[] b1 = new double[h1]; // Biases for the first layer
    public double[] b2 = new double[k]; // Biases for the second layer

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
        // Initialize weights and biases with random values
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < h1; j++) {
                W1[i][j] = Math.random() * 2.0 - 1.0; // Small random values
            }
        }

        for (int i = 0; i < h1; i++) {
            for (int j = 0; j < k; j++) {
                W2[i][j] = Math.random() * 2.0 - 1.0; // Small random values
                b1[i] = Math.random() * 2.0 - 1.0; // Small random values
            }
        }

        for (int i = 0; i < k; i++) {
            b2[i] = Math.random() * 2.0 - 1.0; // Small random values
        }
        return true;
    }

    // -- (4th Step)
    double [] u1 = new double[h1];
    double [] o1 = new double[h1]; 
    double [] u2 = new double[k]; 
    double [] o2 = new double[k]; 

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
            o1[i] = Math.tanh(u1[i]); 
        }

        // 2nd layer (1st hidden layer -> Output layer)
        for (int i = 0; i < k; i++){
            u2[i] = b2[i];
            for (int j = 0; j < h1; j++){
                u2[i] += o1[j] * W2[j][i]; 
            }
        }

        for (int i = 0; i < k; i++){
            o2[i] = sigmoid(u2[i]); 
        }
    }
}