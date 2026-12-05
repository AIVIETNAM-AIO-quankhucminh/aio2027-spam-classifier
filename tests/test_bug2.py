from spam_classifier.filters.naive_bayes_filter import NaiveBayesFilter
from spam_classifier.preprocessing.preprocessor import Preprocessor
from spam_classifier.dataset.email_message import Email
from tests.worked_example import make_train_emails

f = NaiveBayesFilter(Preprocessor([]))
f.fit(make_train_emails())
print(f.log_odds(Email("", "free")))
print(f.log_odds(Email("", "free free free free free")))

f1 = NaiveBayesFilter(Preprocessor([]),min_count=2)
f1.fit(make_train_emails())
print(f1.log_odds(Email("", "hi")))
print(f1.log_odds(Email("", "hi hi hi ")))
print(f1.log_odds(Email("","free free")))
print(f1.log_odds(Email("", "free"*100000)))