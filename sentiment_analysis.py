from textblob import TextBlob
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/ai_tools_reviews.csv")

# Function to classify sentiment
def get_sentiment(text):

    score = TextBlob(text).sentiment.polarity

    if score > 0:
        return "Positive"

    elif score < 0:
        return "Negative"

    else:
        return "Neutral"

# Apply sentiment analysis
df["sentiment"] = df["review"].apply(get_sentiment)

# Save new dataset
df.to_csv(
    "dataset/ai_tools_sentiment.csv",
    index=False
)

print(df.head())

print("\nSentiment Counts:")
print(df["sentiment"].value_counts())
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))

df["sentiment"].value_counts().plot(
    kind="bar"
)

plt.title(
    "Overall Sentiment Distribution"
)

plt.xlabel(
    "Sentiment"
)

plt.ylabel(
    "Count"
)

plt.tight_layout()

plt.savefig(
    "images/sentiment_distribution.png"
)

plt.show()
sentiment_by_tool = pd.crosstab(
    df["tool"],
    df["sentiment"]
)

plt.figure(figsize=(10,6))

sentiment_by_tool.plot(
    kind="bar",
    figsize=(10,6)
)

plt.title(
    "Sentiment Comparison: ChatGPT vs Gemini vs Claude"
)

plt.xlabel("AI Tool")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    "images/tool_comparison.png"
)

plt.show()
ranking = df.groupby("tool")["sentiment"].apply(
    lambda x: (
        (x == "Positive").sum()
        - (x == "Negative").sum()
    )
)

plt.figure(figsize=(8,5))

ranking.sort_values(
    ascending=False
).plot(
    kind="bar"
)

plt.title(
    "AI Tool Sentiment Ranking"
)

plt.xlabel("AI Tool")
plt.ylabel("Sentiment Score")

plt.tight_layout()

plt.savefig(
    "images/tool_ranking.png"
)

plt.show()
from wordcloud import WordCloud

chatgpt_text = " ".join(
    df[df["tool"]=="ChatGPT"]["review"]
)

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(chatgpt_text)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud)
plt.axis("off")

plt.title("ChatGPT Word Cloud")

plt.savefig(
    "images/chatgpt_wordcloud.png"
)

plt.show()
gemini_text = " ".join(
    df[df["tool"]=="Gemini"]["review"]
)

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(gemini_text)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud)
plt.axis("off")

plt.title("Gemini Word Cloud")

plt.savefig(
    "images/gemini_wordcloud.png"
)

plt.show()
claude_text = " ".join(
    df[df["tool"]=="Claude"]["review"]
)

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(claude_text)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud)
plt.axis("off")

plt.title("Claude Word Cloud")

plt.savefig(
    "images/claude_wordcloud.png"
)

plt.show()