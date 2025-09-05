#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <ctime>

struct Point {
    double x, y;  // Features from dataset
    int cluster;  // Cluster ID
};

struct Centroid {
    double x, y;  // Coordinates of the centroid
};

// Function to read CSV and store data in a vector
std::vector<Point> readCSV(const std::string& filename) {
    std::ifstream file(filename);
    std::vector<Point> dataset;
    std::string line;

    if (!file) {
        std::cerr << "Error opening file!" << std::endl;
        exit(1);
    }

    // Skip header
    getline(file, line);


    //reqading each line
    while (getline(file, line)) {
        std::stringstream ss(line);
        std::string value;
        Point p;

        // Read x-coordinate (Annual Income)
        getline(ss, value, ',');
        getline(ss, value, ',');  // Skip CustomerID
        getline(ss, value, ',');  // Skip Genre
        p.x = std::stod(value);  

        // Read y-coordinate (Spending Score)
        getline(ss, value, ',');
        p.y = std::stod(value);

        p.cluster = -1; // Initialize cluster
        dataset.push_back(p);
    }
    return dataset;
}

// Function to calculate Euclidean distance
double euclideanDistance(const Point& p, const Centroid& c) {
    return sqrt(pow(p.x - c.x, 2) + pow(p.y - c.y, 2));
}

// K-Means Clustering
void kMeansClustering(std::vector<Point>& points, int k, int iterations) {
    std::vector<Centroid> centroids(k);

    // Step 1: Initialize centroids randomly
    std::srand(std::time(0));
    for (int i = 0; i < k; ++i) {
        centroids[i] = {points[std::rand() % points.size()].x, 
                        points[std::rand() % points.size()].y};
    }

    for (int iter = 0; iter < iterations; ++iter) {
        // Step 2: Assign each point to the nearest centroid
        for (auto& point : points) {
            double minDist = std::numeric_limits<double>::max();
            int closestCluster = -1;

            for (int i = 0; i < k; ++i) {
                double dist = euclideanDistance(point, centroids[i]);
                if (dist < minDist) {
                    minDist = dist;
                    closestCluster = i;
                }
            }
            point.cluster = closestCluster;
        }

        // Step 3: Recalculate centroids
        std::vector<int> clusterSizes(k, 0);
        std::vector<Centroid> newCentroids(k, {0, 0});

        for (const auto& point : points) {
            newCentroids[point.cluster].x += point.x;
            newCentroids[point.cluster].y += point.y;
            clusterSizes[point.cluster]++;
        }

        for (int i = 0; i < k; ++i) {
            if (clusterSizes[i] > 0) {
                centroids[i].x = newCentroids[i].x / clusterSizes[i];
                centroids[i].y = newCentroids[i].y / clusterSizes[i];
            }
        }
    }
}

// Main Function
int main() {
    int choice;
    std::vector<Point> points;
    
    std::cout << "Choose input method:\n";
    std::cout << "1. Enter data manually\n";
    std::cout << "2. Load from CSV file\n";
    std::cout << "Enter choice (1 or 2): ";
    std::cin >> choice;

    if (choice == 1) {
        int numPoints;
        std::cout << "Enter number of data points: ";
        std::cin >> numPoints;
        std::cout << "Enter " << numPoints << " data points (x y format):\n";
        
        for (int i = 0; i < numPoints; ++i) {
            Point p;
            std::cin >> p.x >> p.y;
            p.cluster = -1;
            points.push_back(p);
        }
    } else if (choice == 2) {
        std::string filename;
        std::cout << "Enter CSV file name: ";
        std::cin >> filename;
        points = readCSV(filename);
    } else {
        std::cerr << "Invalid choice!" << std::endl;
        return 1;
    }

    int k, iterations;
    std::cout << "Enter number of clusters (k): ";
    std::cin >> k;
    std::cout << "Enter number of iterations: ";
    std::cin >> iterations;

    kMeansClustering(points, k, iterations);

    // Display Results
    std::cout << "\nCluster assignments:\n";
    for (const auto& point : points) {
        std::cout << "Point (" << point.x << ", " << point.y << ") -> Cluster " << point.cluster << std::endl;
    }

    return 0;
}


//g++ kmeans_clustering.cpp -o kmeans
//./kmeans