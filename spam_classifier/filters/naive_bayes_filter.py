import spam_classifier.evaluation.report as rp
import math
class NaiveBayesFilter:
    """Detector 3: the same word counts, combined as probabilities."""

    def __init__(self, preprocessor, min_count: int = 1):
        """Words seen fewer than min_count times in training are ignored."""
        self.min_count = min_count
        self.preprocessor = preprocessor
        self.prob_spam =None
        self.prob_normal=None

    def fit(self, emails: list):
        """Count each word in spam and in normal training emails, and count the emails.

        Store the word counts in two dicts: self.spam_counts and self.normal_counts.
        """
        self.spam_counts = {}
        self.normal_counts = {}
        training_vocab = []
        for email in emails:
            words_list = self.preprocessor.tokenize(email)
            training_vocab+words_list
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
            for word in set(training_vocab):
                if self.spam_counts.get(word,0) < self.min_count:
                    self.spam_counts.pop(word)
                if self.normal_counts.get(word,0) < self.min_count:
                    self.normal_counts.pop(word)
        self.total_spam_words=sum([x[1] for x in self.spam_counts.items()])
        self.total_normal_words=sum([x[1] for x in self.normal_counts.items()])
        self.prob_spam, self.prob_normal, self.vocab_size = self.calculate_prior_prob(emails)
        return self.spam_counts, self.normal_counts 

    def calculate_prior_prob(self,emails):
        num_spam = rp.dataset_stats(emails)['num_spam']
        num_normal = rp.dataset_stats(emails)[ 'num_not_spam']
        total_emails = rp.dataset_stats(emails)['num_emails'] 
        self.prob_spam = num_spam/total_emails
        self.prob_normal = num_normal/total_emails
        self.vocab_size= len(set([x for x in self.spam_counts ]+[y for y in self.normal_counts]))
        return self.prob_spam, self.prob_normal,self.vocab_size
        
    def log_odds(self, email) -> float:
        """Return the spam log score minus the normal log score, using +1 smoothing.

        Skip words seen in neither class.
        """
        #create the dictionary of the test email
        email_dict={}
        words_list = self.preprocessor.tokenize(email)
        for word in words_list:
            if word not in email_dict:
                email_dict[word]=1
            else:
                email_dict[word]+=1
        
        #calculate P(word|class) then return a list of pairs of word,prob
        word_prob_spam = []
        word_prob_normal = []
        for word in words_list:
            # skip words seen in neither class (e.g. "for")
            if word not in self.spam_counts and word not in self.normal_counts:
                continue
            #+1 smoothing
            prob_word_given_spam = (self.spam_counts.get(word,0) + 1) / (self.total_spam_words + self.vocab_size)
            prob_word_given_normal = (self.normal_counts.get(word,0) + 1) / (self.total_normal_words + self.vocab_size)
            
            word_prob_spam.append((word,prob_word_given_spam))
            word_prob_normal.append((word,prob_word_given_normal))

        #calculate log_odd_score to prevent underflow
        log_spam_score = math.log(self.prob_spam) + sum([math.log(pair[1]) for pair in word_prob_spam])
        log_normal_score = math.log(self.prob_normal) + sum([math.log(pair[1]) for pair in word_prob_normal])
        log_odds_score = log_spam_score-log_normal_score
        return log_odds_score
    
    def predict(self, email) -> bool:
        """Return True (spam) when log_odds(email) > 0."""
        prediction = self.log_odds(email)
        if prediction >0:
            return True
        return False

    def spam_probability(self, email) -> float:
        """Return how likely the email is spam, from 0.0 to 1.0: 1 / (1 + e^(-log_odds))."""
        log_odds_score = self.log_odds(email)
        if log_odds_score < -709: 
            return 1/(1+0)
        return 1 / (1 + math.exp(-log_odds_score))
    
