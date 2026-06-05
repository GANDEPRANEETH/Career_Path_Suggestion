import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier


df = pd.read_excel("career_dataset_fixed.xlsx")


def get_main_category(career):

    c = str(career).lower()

    if any(x in c for x in [
        "ai",
        "machine learning",
        "deep learning",
        "nlp",
        "computer vision"
    ]):
        return "Artificial Intelligence"

    elif "data" in c:
        return "Data Science & Analytics"

    elif "cloud" in c:
        return "Cloud Computing"

    elif "cyber" in c or "security" in c:
        return "Cybersecurity"

    elif "backend" in c:
        return "Backend Development"

    elif "frontend" in c or "web" in c:
        return "Web Development"

    elif "full stack" in c:
        return "Full Stack Development"

    elif "mobile" in c or "android" in c or "ios" in c:
        return "Mobile App Development"

    elif "ux" in c or "ui" in c:
        return "UI/UX Design"

    elif "devops" in c:
        return "DevOps"

    elif "qa" in c or "tester" in c:
        return "Quality Assurance"

    elif "linux" in c:
        return "Linux Administration"

    elif "blockchain" in c:
        return "Blockchain"

    elif "scrum" in c:
        return "Project Management"

    else:
        return "Software Engineering"

df['Main_Category'] = df['Career'].apply(get_main_category)


X = df["Skill"]
y = df["Main_Category"] 

vectorizer = TfidfVectorizer(stop_words='english')
X_vectorized = vectorizer.fit_transform(X.astype(str))


model = KNeighborsClassifier(n_neighbors=5, weights='distance')
model.fit(X_vectorized, y)

print("Model Trained Successfully on Main Categories!\n")


user_skill = input("Enter your skills (e.g., Python, Cloud, Mobile): ")
user_vector = vectorizer.transform([user_skill.lower()])


prediction = model.predict(user_vector)

print("\nRecommended Main Career Category:")
print(prediction[0])

predicted_career = prediction[0]

matching_careers = df[
    df["Career"].apply(
        lambda x: get_main_category(x) == predicted_career
    )
]["Career"].unique()

best_role = matching_careers[0]


print("\nBest Role:")
print(best_role)

suggested_roles = [
    role for role in matching_careers
    if role != best_role
]

print("\nSuggested Roles:")

for role in suggested_roles[:4]:
    print(role)