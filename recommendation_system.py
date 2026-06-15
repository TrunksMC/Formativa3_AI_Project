"""Simple módulo inicial para un sistema de recomendación.

Contiene una implementación básica de:
- Recomendación basada en contenido (TF-IDF + similitud coseno)
- Filtrado colaborativo basado en ítems (matriz usuario-ítem + similitud)

Diseñado como punto de partida: sustituye/expande según datos reales.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RecommendationSystem:
	"""Clase simple que expone métodos para entrenar y recomendar.

	Métodos principales:
	- fit_content_based(items_df, item_id_col, text_col)
	- recommend_content(item_id, top_n)
	- fit_user_item(interactions_df, user_col, item_col)
	- recommend_for_user(user_id, top_n)
	"""

	def __init__(self):
		# Componentes para content-based
		self._tfidf: Optional[TfidfVectorizer] = None
		self._item_ids: Optional[np.ndarray] = None
		self._item_tfidf_matrix: Optional[np.ndarray] = None

		# Componentes para collaborative (item-item)
		self._item_similarity: Optional[np.ndarray] = None
		self._user_item_matrix: Optional[pd.DataFrame] = None

	def fit_content_based(self, items_df: pd.DataFrame, item_id_col: str = "id", text_col: str = "description") -> None:
		"""Ajusta un modelo TF-IDF sobre la columna de texto de los ítems.

		items_df: DataFrame con al menos columnas `item_id_col` y `text_col`.
		"""
		texts = items_df[text_col].fillna("").astype(str).values
		self._tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
		self._item_tfidf_matrix = self._tfidf.fit_transform(texts)
		self._item_ids = items_df[item_id_col].values

	def recommend_content(self, item_id, top_n: int = 5) -> List:
		"""Devuelve los `top_n` ítems más similares al `item_id` según TF-IDF.

		Retorna una lista de item ids (no incluye el propio item_id).
		"""
		if self._tfidf is None or self._item_tfidf_matrix is None:
			raise RuntimeError("Modelo content-based no entrenado. Llama a fit_content_based primero.")

		# localizar índice del item
		try:
			idx = int(np.where(self._item_ids == item_id)[0][0])
		except Exception:
			raise KeyError(f"item_id {item_id} no encontrado en los datos ajustados.")

		query_vec = self._item_tfidf_matrix[idx]
		sims = cosine_similarity(query_vec, self._item_tfidf_matrix).ravel()
		sims[idx] = -1  # excluir el propio
		top_idx = np.argpartition(-sims, range(min(top_n, len(sims) - 1)))[:top_n]
		top_sorted = top_idx[np.argsort(-sims[top_idx])]
		return [self._item_ids[i] for i in top_sorted]

	def fit_user_item(self, interactions_df: pd.DataFrame, user_col: str = "user_id", item_col: str = "item_id") -> None:
		"""Construye una matriz usuario-ítem (valores binarios o explicitos).

		interactions_df puede contener una columna `rating` para ponderar, o
		asumimos interacción binaria si no existe.
		"""
		if "rating" in interactions_df.columns:
			pivot = interactions_df.pivot_table(index=user_col, columns=item_col, values="rating", fill_value=0)
		else:
			pivot = interactions_df.assign(value=1).pivot_table(index=user_col, columns=item_col, values="value", fill_value=0)

		self._user_item_matrix = pivot

		# calcular similitud ítem-ítem
		item_matrix = pivot.T.values  # items x users
		if item_matrix.shape[1] == 0:
			self._item_similarity = np.zeros((item_matrix.shape[0], item_matrix.shape[0]))
		else:
			self._item_similarity = cosine_similarity(item_matrix)

	def recommend_for_user(self, user_id, top_n: int = 10) -> List:
		"""Recomienda ítems para un usuario usando un enfoque item-based simple.

		- Obtiene los ítems con los que el usuario interactuó
		- Proyecta similitud de esos ítems sobre el resto
		- Devuelve los `top_n` con mayor puntuación
		"""
		if self._user_item_matrix is None or self._item_similarity is None:
			raise RuntimeError("Modelo colaborativo no entrenado. Llama a fit_user_item primero.")

		if user_id not in self._user_item_matrix.index:
			return []

		user_vector = self._user_item_matrix.loc[user_id].values  # ítems
		# score por ítem = suma(simi * interacción)
		scores = self._item_similarity.dot(user_vector)

		# eliminar ítems ya vistos
		seen_mask = user_vector > 0
		scores[seen_mask] = -np.inf

		top_idx = np.argpartition(-scores, range(min(top_n, len(scores) - 1)))[:top_n]
		top_sorted = top_idx[np.argsort(-scores[top_idx])]
		item_ids = list(self._user_item_matrix.columns)
		return [item_ids[i] for i in top_sorted if not np.isneginf(scores[i])]


if __name__ == "__main__":
	# Ejemplo mínimo de uso
	items = pd.DataFrame([
		{"id": "A", "description": "Action movie with car chases"},
		{"id": "B", "description": "Romantic comedy with feel-good moments"},
		{"id": "C", "description": "Action thriller with spies and technology"},
		{"id": "D", "description": "Documentary about nature and animals"},
		{"id": "E", "description": "Comedy show with stand-up sketches"},
	])

	rs = RecommendationSystem()
	rs.fit_content_based(items, item_id_col="id", text_col="description")
	print("Recomendaciones (content) para 'A':", rs.recommend_content("A", top_n=3))

	interactions = pd.DataFrame([
		{"user_id": "u1", "item_id": "A"},
		{"user_id": "u1", "item_id": "C"},
		{"user_id": "u2", "item_id": "B"},
		{"user_id": "u2", "item_id": "E"},
	])
	rs.fit_user_item(interactions, user_col="user_id", item_col="item_id")
	print("Recomendaciones (collab) para 'u1':", rs.recommend_for_user("u1", top_n=3))

