#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>

using namespace std;

// Structure to store patient data
struct Patient
{
    vector<double> features;
    int label;
};

// Function to read CSV file and load data
vector<Patient> readCSV(const string &filename)
{
    ifstream file(filename);
    vector<Patient> dataset;
    string line;

    if (!file)
    {
        cerr << "Error opening file!" << endl;
        exit(1);
    }

    getline(file, line); // Skip header
    while (getline(file, line))
    {
        stringstream ss(line);
        string value;
        Patient p;

        // Read 8 features
        for (int i = 0; i < 8; i++)
        {
            getline(ss, value, ',');
            p.features.push_back(stod(value));
        }

        // Last column is the label
        getline(ss, value, ',');
        p.label = stoi(value);

        dataset.push_back(p); // 9th value is disease lable
    }
    return dataset;
}

// Function to compute dot product
double dotProduct(const vector<double> &a, const vector<double> &b)
{
    double result = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        result += a[i] * b[i];
    }
    return result;
}

// Basic Linear SVM for binary classification
int svmPredict(const vector<double> &features, const vector<double> &weights, double bias)
{
    double result = dotProduct(features, weights) + bias; // y=w.x +b
    return (result >= 0) ? 1 : 0;
}

// Train an SVM model using a simple perceptron-like algorithm
pair<vector<double>, double> trainSVM(const vector<Patient> &dataset, double learningRate, int epochs)
{
    vector<double> weights(dataset[0].features.size(), 0); //  first patient in the dataset-> size=8
    double bias = 0;                                       // A constant added to help the decision boundary shift correctly

    for (int epoch = 0; epoch < epochs; ++epoch)
    {
        for (const auto &patient : dataset)
        {
            int prediction = svmPredict(patient.features, weights, bias);
            // Uses the current weights and bias to predict if the patient has diabetes (1) or not (0).
            int error = patient.label - prediction;

            // Update weights
            for (size_t i = 0; i < weights.size(); ++i)
            {
                weights[i] += learningRate * error * patient.features[i];
            }
            bias += learningRate * error;
        }
    }
    return {weights, bias};
}

int main()
{
    // Load dataset
    string filename = "diabetes.csv";
    vector<Patient> dataset = readCSV(filename);

    // Train SVM Model
    double learningRate = 0.01;
    int epochs = 1000;
    pair<vector<double>, double> model = trainSVM(dataset, learningRate, epochs);

    vector<double> weights = model.first;
    double bias = model.second;

    // Test with a sample patient
    vector<double> testPatient = {0, 300, 140, 35, 300, 33.6, 0.627, 50};
    int prediction = svmPredict(testPatient, weights, bias);

    cout << "Disease Prediction: " << (prediction == 1 ? "Diabetic" : "Non-Diabetic") << endl;

    return 0;
}
