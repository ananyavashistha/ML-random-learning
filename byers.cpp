#include <iostream>
#include <map>
#include <vector>
#include <sstream>
using namespace std;

// Training Data (Spam and Not Spam Emails)
vector<string> spamEmails = {"free win iPhone now", "congratulations won prize", "earn money fast easy"};
vector<string> notSpamEmails = {"meeting 5PM today", "project deadline tomorrow"};

// Function to count word occurrences in emails
map<string, int> countWords(vector<string> emails) {
    map<string, int> wordCount;
    for (string email : emails) {
        stringstream ss(email);
        string word;
        while (ss >> word) {
            wordCount[word]++;
        }
    }
    return wordCount;
}

// Naïve Bayes Classification Function
string classifyEmail(string inputEmail) {
    // Count word occurrences in spam and not spam emails
    map<string, int> spamWordCount = countWords(spamEmails);
    map<string, int> notSpamWordCount = countWords(notSpamEmails);

    // Compute prior probabilities
    double pSpam = (double) spamEmails.size() / (spamEmails.size() + notSpamEmails.size());
    double pNotSpam = 1 - pSpam;

    // Compute likelihoods
    double spamProbability = pSpam;
    double notSpamProbability = pNotSpam;

    stringstream ss(inputEmail); // process a string as if it were a stream of words
    string word;
    while (ss >> word) {
        // Multiply probabilities for each word found in input
        spamProbability *= (double) (spamWordCount[word] + 1) / (spamEmails.size() + spamWordCount.size());
        notSpamProbability *= (double) (notSpamWordCount[word] + 1) / (notSpamEmails.size() + notSpamWordCount.size());
    }

    // Determine classification (without emojis)
    return (spamProbability > notSpamProbability) ? "Spam" : "Not Spam";
}

int main() {
    string inputEmail;
    cout << "Enter email text: ";
    getline(cin, inputEmail);  // Read full email text

    string result = classifyEmail(inputEmail);
    cout << "Prediction: " << result << endl;

    return 0;
}
