"""Character n-gram TF-IDF with smoothed IDF and cosine similarity."""
import math
import re
from collections import Counter

def terms(text):
    text=re.sub(r"\s\s+"," ",text.lower())
    return Counter(text[i:i+n] for n in range(2,5) for i in range(len(text)-n+1))

class TFIDF:
    def __init__(self,catalog,backend="auto"):
        self.entries=catalog
        docs=[" · ".join(dict.fromkeys([c["name"],c["description"],*c.get("goals",[])]))
              for c in catalog]
        self.backend="stdlib"
        if backend!="stdlib":
            try:
                import sklearn
                from sklearn.feature_extraction.text import TfidfVectorizer
            except ImportError:
                if backend=="sklearn":
                    raise SystemExit("scikit-learn을 설치하거나 --tfidf-backend stdlib를 지정하세요.")
            else:
                self.backend="sklearn-"+sklearn.__version__
                self.vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(2,4),smooth_idf=True,norm="l2")
                self.matrix=self.vectorizer.fit_transform(docs)
                return
        docs=[terms(d) for d in docs]
        df=Counter(t for doc in docs for t in doc)
        self.idf={t:1+math.log((1+len(docs))/(1+freq)) for t,freq in df.items()}
        self.matrix=[self.vector(doc) for doc in docs]

    def vector(self,counts):
        vec={t:n*self.idf[t] for t,n in counts.items() if t in self.idf}
        norm=math.sqrt(sum(v*v for v in vec.values())) or 1
        return {t:v/norm for t,v in vec.items()}

    def search(self,text,top_k=5,candidate_ids=None):
        if self.backend=="stdlib":
            q=self.vector(terms(text))
            scores=[sum(x*doc.get(t,0) for t,x in q.items()) for doc in self.matrix]
        else:
            scores=(self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()
        hits=[{"id":c["id"],"name":c["name"],"score":float(score)}
              for c,score in zip(self.entries,scores) if candidate_ids is None or c["id"] in candidate_ids]
        hits.sort(key=lambda x:-x["score"])
        return {"candidates":hits[:top_k]}
