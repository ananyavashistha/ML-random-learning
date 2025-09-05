#include <iostream>
#include <vector>
using namespace std;

// Dataset: Binary presence of words
struct Review
{
    vector<int> features; // 1 for presence, 0 for absence
    int label;            // 1 for Positive, 0 for Negative
};

// Bernoulli Naive Bayes Model
class BernoulliNB
{
private:
    double prior_pos, prior_neg;                 // Probability of positive/negative review
    vector<double> cond_prob_pos, cond_prob_neg; // Probability of each word appearing in positive/negative reviews
    int feature_count;                           // Number of features (words)

public:
    BernoulliNB(int features) : feature_count(features)
    {
        cond_prob_pos.resize(features, 0);
        cond_prob_neg.resize(features, 0);
    }

    void train(vector<Review> &dataset)
    {
        int pos_count = 0, neg_count = 0;
        vector<int> pos_word_count(feature_count, 0), neg_word_count(feature_count, 0);

        // Count occurrences
        for (auto &review : dataset)
        {
            if (review.label == 1)
            {
                pos_count++;
                for (int i = 0; i < feature_count; i++)
                    pos_word_count[i] += review.features[i]; // For each word: if it’s present (1), add it to the count for that word
            }
            else
            {
                neg_count++;
                for (int i = 0; i < feature_count; i++)
                    neg_word_count[i] += review.features[i];
            }
        }

        // Compute prior probabilities
        prior_pos = (double)pos_count / dataset.size();
        prior_neg = (double)neg_count / dataset.size();

        // Compute conditional probabilities (with Laplace smoothing)
        for (int i = 0; i < feature_count; i++)
        {
            cond_prob_pos[i] = (pos_word_count[i] + 1.0) / (pos_count + 2.0);
            cond_prob_neg[i] = (neg_word_count[i] + 1.0) / (neg_count + 2.0);
        }
    }

    int predict(vector<int> &test_features)
    {
        double prob_pos = prior_pos, prob_neg = prior_neg;

        for (int i = 0; i < feature_count; i++)
        {
            if (test_features[i] == 1)
            {
                prob_pos *= cond_prob_pos[i]; // probability that this word appears in positive reviews
                prob_neg *= cond_prob_neg[i];
            }
            else
            {
                prob_pos *= (1 - cond_prob_pos[i]);
                prob_neg *= (1 - cond_prob_neg[i]);
            }
        }

        return (prob_pos > prob_neg) ? 1 : 0;
    }
};

int main()
{
    // Sample dataset: Presence (1) or Absence (0) of words in reviews
    // Words: "Good", "Bad", "Love", "Hate"
    vector<Review> dataset = {
        {{1, 0, 1, 0}, 1}, // "Good Love" -> Positive
        {{0, 1, 0, 1}, 0}, // "Bad Hate" -> Negative
        {{1, 0, 0, 0}, 1}, // "Good" -> Positive
        {{0, 1, 0, 1}, 0}  // "Bad Hate" -> Negative
    };

    BernoulliNB model(4); // 4 features (words)
    model.train(dataset);

    // User Input for Prediction
    vector<int> test_review(4);
    cout << "Enter presence (1) or absence (0) for the words: Good, Bad, Love, Hate\n";
    for (int i = 0; i < 4; i++)
    {
        cin >> test_review[i];
    }

    int prediction = model.predict(test_review);
    cout << "Prediction: " << (prediction == 1 ? "Positive" : "Negative") << endl;

    return 0;
}