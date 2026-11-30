"""Domain classification of the Debate.org categories, used by Figures 2-4.

Fixed independently of the results. Identity-linked: categories whose debates
mainly or often concern contested political, religious or moral questions tied
to group identity. Core: Politics, Religion, Society, Philosophy, Economics.
Also included because they carry many such debates: Science (evolution,
climate change), Health (abortion, drug policy, vaccines), Education (religion
and curricula in schools) and News (current political events).
"""

IDENTITY_LINKED = {"Politics", "Religion", "Society", "Philosophy", "Economics",
                   "Science", "Health", "Education", "News"}
OTHER = {"Miscellaneous", "People", "Technology", "Entertainment", "Sports", "Games",
         "Funny", "Arts", "Music", "Movies", "TV", "Places-Travel", "Cars", "Fashion"}
