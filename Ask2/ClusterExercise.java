import java.io.BufferedReader;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.Arrays;



public class ClusterExercise {
    
    // Constants
    public static final int M = 9; // Number of categories
    
    // Data array
    public double[][] data = new double[1100][2]; // Data array

    // Array to hold the centroids for each category
    public double[][] centers = new double[M][2]; // Centroids array

    // Array to hold the categories for each data point
    public int[] categories = new int[data.length]; // Categories array

    // Global variables to store the best solution found
    double bestError = Double.MAX_VALUE;
    int[] bestCategories = null;
    double[][] bestCenters = new double[M][2];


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

    public void initialize_centers() {
        // Initialize the centers for each category

        int[] selectedIndices = new int[M];
        Arrays.fill(selectedIndices, -1); // Initialize with -1 to indicate no indices selected yet
        
        for (int i = 0; i < M; i++) {

            int randomIndex = (int) (Math.random() * data.length);

            while (isAlreadySelected(selectedIndices, randomIndex)) {
                randomIndex = (int) (Math.random() * data.length);
            }

            centers[i][0] = data[randomIndex][0];
            centers[i][1] = data[randomIndex][1];
            selectedIndices[i] = randomIndex;
        }
        // For debugging: print the initialized centers
        /*System.out.println("Initialized centers:");
        for (int i = 0; i < M; i++) {
            System.out.println("Center " + i + ": (" + centers[i][0] + ", " + centers[i][1] + ")");
        }*/

    }

    public boolean isAlreadySelected(int[] selectedIndices, int index) {
        for (int i = 0; i < selectedIndices.length; i++) {
            if (selectedIndices[i] == index) {
                return true;
            }
        }
        return false;
    }

    public void assign_categories() {
        // Assign categories to each data point based on the closest center
        for (int i = 0; i < data.length; i++) {

            double minDistance = Double.MAX_VALUE;
            int closestCenterIndex = -1;

            for (int j = 0; j < M; j++) {
                double distance = eucl_distance(data[i], centers[j]);
                if (distance < minDistance) {
                    minDistance = distance;
                    closestCenterIndex = j;
                }
            }

            categories[i] = closestCenterIndex;
        }
    }

    public void update_centers() {
        // Update the centers based on the assigned categories
        double[][] newCenters = new double[M][2];
        int[] counts = new int[M];

        for (int i = 0; i < data.length; i++) {
            int category = categories[i];
            newCenters[category][0] += data[i][0];
            newCenters[category][1] += data[i][1];
            counts[category]++;
        }

        for (int j = 0; j < M; j++) {
            if (counts[j] > 0) {
                centers[j][0] = newCenters[j][0] / counts[j];
                centers[j][1] = newCenters[j][1] / counts[j];
            }
        }
    }

    public void runKmeans(int maxIterations) {
        

        int[] previousCategories = null; // Store the previous categories for convergence check
        assign_categories();

        for (int iteration = 0; iteration < maxIterations; iteration++) {
            
            previousCategories = categories.clone(); // Store the current categories before updating
            update_centers();
            assign_categories();

            // Check for convergence (if categories haven't changed)
            if (Arrays.equals(categories, previousCategories)) {
                break;
            }
        }    
    }

    public double error() {
        // Calculate the total error (sum of distances to the closest center)
        double totalError = 0.0;
        for (int i = 0; i < data.length; i++) {
            int category = categories[i];
            double distance = eucl_distance(data[i], centers[category]);
            totalError += distance; // Add the current distance
        }
        return totalError;
    }

    public void findBestSolution(int numRuns) {
        
        for (int run = 0; run < numRuns; run++) {
            
            initialize_centers(); // Initialize centers randomly for each run
            runKmeans(1000); // Run K-means for a maximum of 1000 iterations
            double currentError = error();
            System.out.println("Run " + (run + 1) + ": error = " + currentError);

            if (currentError < bestError) {
                bestError = currentError;
                bestCategories = categories.clone(); // Store the best categories
                for (int j = 0; j < M; j++) {
                    bestCenters[j] = centers[j].clone();
                }
            }
        }

        categories = bestCategories; // Set the categories to the best found solution
        centers = bestCenters; // Set the centers to the best found solution
        System.out.println("Best error: " + bestError);
    }

    public double calculateSillhouette() {
        double totalSillhouette = 0.0;
        for (int i = 0; i < data.length; i++) {
            int category = categories[i];
            double a = 0.0; // Average distance to points in the same cluster
            double b = Double.MAX_VALUE; // Minimum average distance to points in other clusters

            // Calculate a
            int sameClusterCount = 0;
            for (int j = 0; j < data.length; j++) {
                if (i != j && categories[j] == category) {
                    a += eucl_distance(data[i], data[j]);
                    sameClusterCount++;
                }
            }
            if (sameClusterCount > 0) {
                a /= sameClusterCount;
            }

            if (sameClusterCount == 0) {
                continue; 
            }

            // Calculate b
            for (int k = 0; k < M; k++) {
                if (k != category) {
                    double avgDistanceToOtherCluster = 0.0;
                    int otherClusterCount = 0;
                    for (int j = 0; j < data.length; j++) {
                        if (categories[j] == k) {
                            avgDistanceToOtherCluster += eucl_distance(data[i], data[j]);
                            otherClusterCount++;
                        }
                    }
                    if (otherClusterCount > 0) {
                        avgDistanceToOtherCluster /= otherClusterCount;
                        b = Math.min(b, avgDistanceToOtherCluster);
                    }
                }
            }

            // Calculate the silhouette value for this point
            double s = (b - a) / Math.max(a, b);
            totalSillhouette += s;
        }

        return totalSillhouette / data.length; // Return the average silhouette value
    }

    public void writeResults(String filename) throws IOException {
    try (PrintWriter pw = new PrintWriter(new FileWriter(filename))) {
        pw.println("# points");
        for (int i = 0; i < data.length; i++) {
            pw.println(data[i][0] + " " + data[i][1]);
        }
        pw.println("# centers");
        for (int j = 0; j < M; j++) {
            pw.println(bestCenters[j][0] + " " + bestCenters[j][1]);
        }
    }
}   
    
    public static void main(String[] args) throws IOException {
        
        ClusterExercise clusterExercise = new ClusterExercise();
        
        clusterExercise.loadData();
        clusterExercise.findBestSolution(50); // Run K-means 50 times to find the best solution
        System.out.println("Final error: " + clusterExercise.error());
        System.out.println("M = " + clusterExercise.M + ", Silhouette = " + clusterExercise.calculateSillhouette());
        clusterExercise.writeResults("results.txt");
    }
}