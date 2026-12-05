class WordScoreFilter:
    """
    A word's score is its spam rate over its spam rate plus its normal rate, each rate being
    the word's count divided by the total number of words in that class:

        score = (s / S) / (s / S + h / H)

    Normalising by the class totals (as Graham's "A Plan for Spam" does with message counts)
    makes 0.5 neutral however much spam the training set holds, so the fixed threshold works
    on unbalanced training sets too.
    """

    def __init__(self, preprocessor, min_count: int = 1, threshold: float = 0.5):
        """Words seen fewer than min_count times in training are ignored."""
        self.preprocessor = preprocessor
        self.min_count = min_count
        self.threshold = threshold

    def fit(self, emails: list):
        
        """Count each word in spam and in normal training emails.

        Store the counts in two dicts: self.spam_counts and self.normal_counts,
        and the total word count of each class in self.total_spam_words and self.total_normal_words.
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
        self.total_spam_words = sum(self.spam_counts.values())
        self.total_normal_words = sum(self.normal_counts.values())
        return self.spam_counts, self.normal_counts

    def word_score(self, s: int, h: int) -> float:
        """Return (s / S) / (s / S + h / H) for a word seen s times in spam and h times in normal email."""
        spam_rate = s / self.total_spam_words if self.total_spam_words else 0.0
        normal_rate = h / self.total_normal_words if self.total_normal_words else 0.0
        return spam_rate / (spam_rate + normal_rate)
    
    def calculate_word_score(self,email) -> list:
        """Return the list of pair of (word, word score) for known word. Return an empty list if no word is known"""
        email_words_list = self.preprocessor.tokenize(email)
        words_set=set(email_words_list)
        score_list = []
        for word in words_set:
            s = self.spam_counts.get(word,0)
            h = self.normal_counts.get(word,0)
            if s+h < self.min_count or (s+h)==0:
                continue
            score_list.append((word,self.word_score(s,h)))
        return score_list
    
    def score(self, email) -> float:
        """Return the average word score. Skip unknown words. Return 0.0 if none are known."""
        score_list = self.calculate_word_score(email)
        if score_list ==[]:
            return 0.0
        return sum([score[1] for score in score_list])/len(score_list)

    def predict(self,email) -> tuple:
        """Return True (spam) when score(email) > threshold."""
        average_score = self.score(email)
        return average_score > self.threshold, average_score - self.threshold

    def top_spam_words(self, email, k: int = 5) -> list:
        """Return the email's k known words with the highest scores, as (word, score) pairs."""
        word_and_score_list = self.calculate_word_score(email)
        desc_sorted_word_list = sorted(word_and_score_list,key = lambda x: x[1],reverse=True)

        #Return the whole (word,score) list if k larger than number of known words
        if k > len(word_and_score_list): 
            return desc_sorted_word_list
        return desc_sorted_word_list[:k]

    def get_vocabulary(self) -> dict:
        """Return 1 set of distinct words in training set with their word scores. Ignore words seen fewer than min_count times."""
        filtered_vocab = {}
        for word in set(list(self.spam_counts.keys()) + list(self.normal_counts.keys())):
            s = self.spam_counts.get(word,0)
            h = self.normal_counts.get(word,0)
            if s+h < self.min_count or (s+h)==0:
                continue
            filtered_vocab[word] = {"score":self.word_score(s,h),"count":int(s+h)}
        return dict(sorted(filtered_vocab.items(), key=lambda item: (item[1]["score"],item[1]["count"]), reverse=True))