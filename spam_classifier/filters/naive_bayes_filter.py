class NaiveBayesFilter:
    """Detector 3: the same word counts, combined as probabilities."""

    def __init__(self, preprocessor, min_count: int = 1):
        """Words seen fewer than min_count times in training are ignored."""
        self.min_count = min_count
        self.preprocessor = preprocessor

    def fit(self, emails: list):
        """Count each word in spam and in normal training emails, and count the emails.

        Store the word counts in two dicts: self.spam_counts and self.normal_counts.
        """
        self.spam_counts = {}
        self.normal_counts = {}
        for email in emails:
            words_list = self.preprocessor.tokenize(email)
            if email.is_spam:
                for word in words_list:
                    if word not in self.spam_counts:
                        self.spam_counts[word]=1
                    else:
                        self.spam_counts[word]+=1
            else: 
                for word in words_list:
                    if word not in self.normal_counts:
                        self.normal_counts[word]=1
                    else:
                        self.normal_counts[word]+=1
        return self.spam_counts, self.normal_counts 

    def log_odds(self, email) -> float:
        """Return the spam log score minus the normal log score, using +1 smoothing.

        Skip words seen in neither class.
        """
        #calculate P(word|class)
        self.spam_counts, self.normal_counts = self.fit([email]) 
        word_prob_spam = {}
        word_prob_normal = {}
        for word in self.spam_counts:
            #+1 for each word to prevent 1 word_prob = 0 wrongly classify total email probability
            prob_word_given_spam = (self.spam_counts[word]+1)/sum([word[1] for word in self.spam_counts.items()])
            word_prob_spam[word]=prob_word_given_spam
        for word in self.normal_counts:
            # +1 smoothing
            prob_word_given_normal = (self.normal_counts[word]+1)/sum([word[1] for word in self.normal_counts.items()])
            word_prob_normal[word]=prob_word_given_normal


    def predict(self, email) -> bool:
        """Return True (spam) when log_odds(email) > 0."""
        

    def spam_probability(self, email) -> float:
        """Return how likely the email is spam, from 0.0 to 1.0: 1 / (1 + e^(-log_odds))."""
        raise NotImplementedError
