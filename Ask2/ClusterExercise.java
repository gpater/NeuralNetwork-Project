import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;

public class ClusterExercise {
    
    // Constants
    public static final int M = 3;
    
    // Data array
    public double[][] data = new double[1100][2]; // Data array

    public void loadData() {
        try {
            // Load data from CSV file
            String filePath = "clustering_1100.txt";
            BufferedReader br = new BufferedReader(new FileReader(filePath));
            
            String line;
            int index = 0;
            while ((line = br.readLine()) != null) {
                // Split the line into parts based on whitespace
                String[] parts = line.trim().split("\\s+");
                // Get the data values (assuming the first two parts are the data values)
                double x1 = Double.parseDouble(parts[0]);
                double x2 = Double.parseDouble(parts[1]);

                data[index][0] = x1;
                data[index][1] = x2;
                index++;
            }

            if (index != 1100) {
                System.err.println("Warning: Expected 1100 data points, but found " + index);
            }

            else {
                System.out.println("Data loaded successfully. Total data points: " + index);
            }

            br.close();
        } catch (IOException e) {
            e.printStackTrace();
        }
    }


    public static double eucl_distance(double[] point1, double[] point2) {
        // Calculate the Euclidean distance between two points
        double sum = 0.0;
        for (int i = 0; i < point1.length; i++) {
            sum += Math.pow(point1[i] - point2[i], 2);
        }
        return Math.sqrt(sum);
    }


    public static void main(String[] args) {
        ClusterExercise clusterExercise = new ClusterExercise();
        clusterExercise.loadData();

        double[] a = {0.0, 0.0};
        double[] b = {2.0, 0.0};
        System.out.println(eucl_distance(a, b));
    }
}