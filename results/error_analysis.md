# Error analysis (dev set, 20 real mistakes)

All examples come from the dev split, never from test. The deployed thresholds
are Naive Bayes (NB) 0.97 and softmax (SM) 0.89. At those thresholds there are
**no false positives** on dev, only false negatives: 5 for NB and 24 for SM, so
25 different messages in total (4 are missed by both models). Sources:
`results/errors_dev_naive_bayes.csv` and `results/errors_dev_softmax.csv`.

To show ham mistakes as well (Group F), we also list the 6 ham messages that
one of the models flags at the default threshold of 0.50. They were found by
scoring the dev split with the saved models. Nothing was retrained.

Scores are P(spam). "OOV" = tokens not in the training vocabulary.

## Summary

| Group | What goes wrong | Examples | Mostly hurts |
|---|---|---|---|
| A | Spam written like a personal chat message | 4 | Both models |
| B | Very short spam, too little evidence | 3 | Both |
| C | Broken URLs and many unknown tokens | 3 | Softmax |
| D | Spam that copies a service or account notice | 3 | Softmax |
| E | Clear spam lost only because of the high threshold | 2 | Softmax |
| F | Ham flagged as spam at threshold 0.50 | 5 | Both, differently |

## A. Spam that sounds like a chat message (4)

| # | Message (shortened) | NB | SM | OOV |
|---|---|---|---|---|
| 253 | "Do you realize that in about 40 years, we'll have thousands of old ladies running around with tattoos?" | 0.000001 | 0.064 | 4/18 |
| 280 | "Sorry I missed your call let's talk when you have the time. I'm on 07090201529" | 0.000025 | 0.120 | 0/15 |
| 141 | "Would you like to see my XXX pics they are so hot they were nearly banned in the uk!" | 0.000233 | 0.075 | 1/20 |
| 27 | "We know someone who you know that fancies you. Call 09058097218 to find out who. POBox 6, LS15HB 150p" | caught | 0.858 | 1/19 |

**Why:** these use ordinary ham words ("sorry", "missed your call", "you know",
"would you like"). Both models count words, so a spam message written in ham
vocabulary scores as ham. Message 280 shows a clear weakness. The only
spam signal is the premium number (070…), and the tokenizer turns every number
into the same `NUM` token, so "07090201529" looks like any phone number or time.
These are the hardest errors. A bag-of-words model cannot see intent.

## B. Very short spam (3)

| # | Message | NB | SM | OOV |
|---|---|---|---|---|
| 44 | "ringtoneking 84484" | 0.467 | caught | 1/2 |
| 650 | "PRIVATE! Your 2003 Account Statement for 078" | caught | 0.866 | 0/8 |
| 582 | "Adult 18 Content Your video will be with you shortly" | caught | 0.712 | 0/10 |

**Why:** with 2 to 10 tokens there is very little evidence. In message 44 one of
the two tokens is unknown, so NB decides on `NUM` alone and lands near its prior.
NB catches 650 and 582 because a few words carry large log-ratios
("private" and "statement" +3.7 each, "video" +4.2, "content" +3.3). Softmax spreads its weight over many
features, so short messages rarely reach 0.89.

## C. Broken URLs and many unknown tokens (3)

| # | Message (shortened) | NB | SM | OOV |
|---|---|---|---|---|
| 235 | "http//tms. widelive.com/index. wml?id=820554ad0a1705572711&first=true¡C C Ringtone¡" | caught | 0.399 | 4/11 |
| 294 | "U were outbid by simonwatson5120 on the Shinco DVD Plyr. 2 bid again, visit sms. ac/smsrewards…" | caught | 0.592 | 8/24 |
| 58 | "Your credits have been topped up for http://www.bubbletext.com Your renewal Pin is tgxxrz" | caught | 0.718 | 3/13 |

**Why:** the URLs are broken by spaces ("http//tms. widelive.com"), so our URL
rule does not fire and the pieces become unknown words that both models ignore.
Message 294 has 8 unknown tokens out of 24. A URL-ish feature (".com", "www")
or character n-grams would help here.

## D. Spam that copies a real service notice (3)

| # | Message (shortened) | NB | SM | OOV |
|---|---|---|---|---|
| 749 | "Customer service announcement. We recently tried to make a delivery to you but were unable to do so, please call 07090298926…" | caught | 0.820 | 0/26 |
| 96 | "Sorry! U can not unsubscribe yet. THE MOB offer package has a min term of 54 weeks…" | caught | 0.442 | 4/29 |
| 769 | "SplashMobile: Choose from 1000s of gr8 tones each wk! This is a subscrition service…" | caught | 0.793 | 5/28 |

**Why:** these imitate delivery, subscription and account messages and use
neutral words ("customer service", "delivery", "service"). NB still catches
them through a few typical spam words ("tones" x2 +12.7, "unsubscribe" +6.1,
"mob" +6.1).
Softmax gives them 0.44 to 0.82, which is below its high threshold.

## E. Clear spam lost to the threshold (2)

| # | Message (shortened) | NB | SM |
|---|---|---|---|
| 620 | "Camera - You are awarded a SiPix Digital Camera! call 09061221066 fromm landline. Delivery within 28 days" | caught | 0.820 |
| 705 | "BIG BROTHER ALERT! The computer has selected u for 10k cash or #150 voucher. Call 09064018838…" | caught | 0.880 |

**Why:** the softmax model does recognise these as spam (0.82 and 0.88) and
would flag them at its default 0.50. They are lost only because 0.89 was
needed to reach 99% precision on dev. 10 of the 24 softmax misses score
between 0.80 and 0.89. Softmax scores are spread out, while NB scores sit near 0
or 1, so the same precision target costs softmax much more recall (0.755 against
0.949 on dev).

## F. Ham flagged as spam at threshold 0.50 (5)

| # | Message | NB | SM | Flagged by |
|---|---|---|---|---|
| 626 | "No pic. Please re-send." | 0.962 | 0.148 | NB |
| 354 | "No calls..messages..missed calls" | 0.860 | 0.081 | NB |
| 259 | "U WILL SWITCH YOUR FONE ON DAMMIT!!" | 0.665 | 0.265 | NB |
| 559 | "Your opinion about me? 1. Over 2. Jada 3. Kusruthi 4. Lovable 5. Silent 6. Spl character…" | 0.207 | 0.887 | SM |
| 536 | "Funny fact Nobody teaches volcanoes 2 erupt, tsunamis 2 arise, hurricanes 2 sway aroundn…" | 0.003 | 0.692 | SM |

**Why:** NB is fooled by short messages made of spam-leaning words ("pic"
+2.2, "re" +1.5, "calls" x2 +3.5, "messages" +1.7). With only 3 to 5 tokens a single
word decides. Softmax is fooled by `NUM`: messages 559 and 536 contain 9 and 4
numbers ("1.", "2." or "2" used as "to"), and `NUM` carries one of the largest
spam weights in the softmax model. That is the same weight that sends the
obfuscated "C0ngr4tul4t10n5" message towards spam in the demo. At the deployed
thresholds (0.97 and 0.89) all 5 are correctly ham. This is why we raised the
thresholds.

## What we learn

1. Most remaining errors are **false negatives**. That is the trade we chose:
   blocking a real message is worse than letting an advert through.
2. Collapsing every number into `NUM` hides the strongest spam signal (premium
   numbers 09…, 070…, short codes) and over-rewards harmless numbers. Splitting
   it into `NUM_PHONE`, `NUM_SHORTCODE` and `NUM_SMALL` is the most promising
   fix.
3. Broken URLs and unknown tokens (Group C) would need character n-grams or URL
   rules.
4. Spam written in ham words (Group A) is beyond any bag-of-words model.
