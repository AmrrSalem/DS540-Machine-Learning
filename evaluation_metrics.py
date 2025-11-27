"""
Enhanced Evaluation Metrics for RL-based Recommendation Systems

This module provides comprehensive metrics beyond accuracy:
- Diversity: Variety of recommendations
- Novelty: How unpopular/unknown recommended items are
- Coverage: Percentage of catalog recommended
- Serendipity: Unexpected yet relevant recommendations
"""

import numpy as np
from collections import defaultdict
from scipy.spatial.distance import cosine


def calculate_diversity(recommended_items):
    """
    Calculate intra-list diversity
    
    Diversity = number of unique items / total recommendations
    Higher diversity = more variety in recommendations
    
    Args:
        recommended_items: List of item IDs recommended
    
    Returns:
        float: Diversity score [0, 1]
    """
    if len(recommended_items) <= 1:
        return 0.0
    
    unique_items = len(set(recommended_items))
    return unique_items / len(recommended_items)


def calculate_novelty(recommended_items, item_popularity, total_interactions):
    """
    Calculate novelty of recommendations
    
    Novelty = average inverse popularity of recommended items
    Higher novelty = recommending less popular (more surprising) items
    
    Args:
        recommended_items: List of item IDs recommended
        item_popularity: Dict mapping item_id to number of interactions
        total_interactions: Total number of interactions in dataset
    
    Returns:
        float: Novelty score [0, 1]
    """
    if not recommended_items:
        return 0.0
    
    novelties = []
    for item in recommended_items:
        popularity = item_popularity.get(item, 0) / total_interactions
        # Novelty is inverse of popularity
        novelty = 1 - popularity if popularity > 0 else 1
        novelties.append(novelty)
    
    return np.mean(novelties)


def calculate_coverage(recommended_items, total_catalog_size):
    """
    Calculate catalog coverage
    
    Coverage = number of unique items recommended / total items in catalog
    Higher coverage = agent explores more of the catalog
    
    Args:
        recommended_items: Set of all item IDs recommended across all sessions
        total_catalog_size: Total number of items in catalog
    
    Returns:
        float: Coverage score [0, 1]
    """
    return len(recommended_items) / total_catalog_size


def calculate_serendipity(recommended_items, user_history, item_similarity_matrix=None):
    """
    Calculate serendipity of recommendations
    
    Serendipity = recommendations that are:
    1. Unexpected (dissimilar to user's history)
    2. Yet relevant (user liked them)
    
    Args:
        recommended_items: List of (item_id, was_accepted) tuples
        user_history: List of item IDs user previously interacted with
        item_similarity_matrix: Dict of dict mapping item pairs to similarity scores
    
    Returns:
        float: Serendipity score [0, 1]
    """
    if not recommended_items or item_similarity_matrix is None:
        return 0.0
    
    serendipity_scores = []
    
    for item_id, was_accepted in recommended_items:
        if not was_accepted:
            continue  # Only count accepted recommendations
        
        # Calculate average similarity to user's history
        similarities = []
        for hist_item in user_history:
            if hist_item in item_similarity_matrix and item_id in item_similarity_matrix[hist_item]:
                similarities.append(item_similarity_matrix[hist_item][item_id])
        
        if similarities:
            avg_similarity = np.mean(similarities)
            # Serendipity = unexpectedness (1 - similarity) given acceptance
            serendipity = 1 - avg_similarity
            serendipity_scores.append(serendipity)
    
    return np.mean(serendipity_scores) if serendipity_scores else 0.0


def calculate_precision_at_k(recommended_items, relevant_items, k=10):
    """
    Calculate Precision@K
    
    Precision@K = (# relevant items in top-K) / K
    
    Args:
        recommended_items: List of recommended item IDs (ordered by rank)
        relevant_items: Set of relevant item IDs
        k: Number of top recommendations to consider
    
    Returns:
        float: Precision@K score [0, 1]
    """
    if not recommended_items or k <= 0:
        return 0.0
    
    top_k = recommended_items[:k]
    relevant_in_top_k = sum(1 for item in top_k if item in relevant_items)
    
    return relevant_in_top_k / min(k, len(top_k))


def calculate_recall_at_k(recommended_items, relevant_items, k=10):
    """
    Calculate Recall@K
    
    Recall@K = (# relevant items in top-K) / (total # relevant items)
    
    Args:
        recommended_items: List of recommended item IDs (ordered by rank)
        relevant_items: Set of relevant item IDs
        k: Number of top recommendations to consider
    
    Returns:
        float: Recall@K score [0, 1]
    """
    if not recommended_items or not relevant_items or k <= 0:
        return 0.0
    
    top_k = recommended_items[:k]
    relevant_in_top_k = sum(1 for item in top_k if item in relevant_items)
    
    return relevant_in_top_k / len(relevant_items)


def calculate_ndcg_at_k(recommended_items, relevant_items_with_ratings, k=10):
    """
    Calculate Normalized Discounted Cumulative Gain at K (NDCG@K)
    
    NDCG considers both relevance and ranking position
    
    Args:
        recommended_items: List of recommended item IDs (ordered by rank)
        relevant_items_with_ratings: Dict mapping item_id to relevance score (e.g., rating)
        k: Number of top recommendations to consider
    
    Returns:
        float: NDCG@K score [0, 1]
    """
    if not recommended_items or not relevant_items_with_ratings or k <= 0:
        return 0.0
    
    # Calculate DCG (Discounted Cumulative Gain)
    dcg = 0.0
    for i, item in enumerate(recommended_items[:k]):
        relevance = relevant_items_with_ratings.get(item, 0)
        # DCG formula: sum(relevance / log2(position + 1))
        dcg += relevance / np.log2(i + 2)  # i+2 because i starts at 0
    
    # Calculate IDCG (Ideal DCG) - best possible ranking
    ideal_relevances = sorted(relevant_items_with_ratings.values(), reverse=True)[:k]
    idcg = 0.0
    for i, relevance in enumerate(ideal_relevances):
        idcg += relevance / np.log2(i + 2)
    
    # NDCG = DCG / IDCG
    return dcg / idcg if idcg > 0 else 0.0


def calculate_all_metrics(agent, env, test_sessions, n_episodes=100, k=10):
    """
    Calculate comprehensive evaluation metrics for recommendation agent
    
    Args:
        agent: Trained RL agent
        env: Recommendation environment
        test_sessions: List of test sessions
        n_episodes: Number of episodes to evaluate
        k: K value for precision/recall/NDCG metrics
    
    Returns:
        dict: Dictionary containing all metrics
    """
    from collections import defaultdict
    
    # Create test environment
    class RecommenderEnv:
        def __init__(self, sessions, all_items, state_size):
            self.sessions = sessions
            self.all_items = all_items
            self.n_items = len(all_items)
            self.state_size = state_size
            self.item_to_idx = {item: idx for idx, item in enumerate(all_items)}
            self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
            self.reset()
        
        def reset(self, session_idx=None):
            if session_idx is None:
                session_idx = np.random.randint(0, len(self.sessions))
            self.current_session = self.sessions[session_idx]
            self.current_step = 0
            if len(self.current_session) > 0:
                state, _, _, _, _ = self.current_session[0]
                return self._encode_state(state)
            return np.zeros(self.state_size, dtype=np.int32)
        
        def _encode_state(self, state):
            return np.array([self.item_to_idx.get(item, 0) for item in state], dtype=np.int32)
        
        def step(self, action):
            if self.current_step >= len(self.current_session):
                return None, 0, True, {}
            state, true_action, reward, next_state, done = self.current_session[self.current_step]
            if action != self.item_to_idx.get(true_action, -1):
                reward = -2
            self.current_step += 1
            next_state_encoded = self._encode_state(next_state) if next_state else None
            return next_state_encoded, reward, done, {'true_action': true_action}
        
        def get_valid_actions(self, state):
            state_items = set(state)
            valid = [idx for idx, item in self.idx_to_item.items() if item not in state_items]
            return valid if valid else list(range(self.n_items))
    
    test_env = RecommenderEnv(test_sessions, env.all_items, env.state_size)
    
    # Metrics storage
    episode_rewards = []
    hit_rates = []
    diversity_scores = []
    novelty_scores = []
    precision_at_k_scores = []
    recall_at_k_scores = []
    ndcg_at_k_scores = []
    coverage_items = set()
    
    # Calculate item popularity from all sessions
    item_popularity = defaultdict(int)
    for session in test_sessions:
        for _, action, _, _, _ in session:
            item_popularity[action] += 1
    total_interactions = sum(item_popularity.values())
    
    # Run evaluation
    for episode in range(min(n_episodes, len(test_sessions))):
        state = test_env.reset(episode)
        episode_reward = 0
        hits = 0
        total_steps = 0
        
        recommended_items = []
        relevant_items = set()  # Items user actually interacted with
        relevant_with_ratings = {}
        user_history = list(state)
        
        original_epsilon = agent.epsilon
        agent.epsilon = 0  # Pure exploitation
        
        done = False
        while not done:
            valid_actions = test_env.get_valid_actions(state)
            action = agent.get_action(state, valid_actions)
            
            item_id = test_env.idx_to_item[action]
            recommended_items.append(item_id)
            coverage_items.add(item_id)
            
            next_state, reward, done, info = test_env.step(action)
            
            # Track relevant items (what user actually chose)
            true_item = info['true_action']
            relevant_items.add(true_item)
            relevant_with_ratings[true_item] = max(0, reward + 5) / 10  # Normalize to [0, 1]
            
            if action == test_env.item_to_idx.get(true_item, -1):
                hits += 1
            
            episode_reward += reward
            total_steps += 1
            state = next_state
            
            if next_state is None:
                break
        
        agent.epsilon = original_epsilon
        
        # Calculate episode metrics
        episode_rewards.append(episode_reward)
        hit_rates.append(hits / total_steps if total_steps > 0 else 0)
        
        # Diversity
        diversity = calculate_diversity(recommended_items)
        diversity_scores.append(diversity)
        
        # Novelty
        novelty = calculate_novelty(recommended_items, item_popularity, total_interactions)
        novelty_scores.append(novelty)
        
        # Precision@K
        precision = calculate_precision_at_k(recommended_items, relevant_items, k)
        precision_at_k_scores.append(precision)
        
        # Recall@K
        recall = calculate_recall_at_k(recommended_items, relevant_items, k)
        recall_at_k_scores.append(recall)
        
        # NDCG@K
        ndcg = calculate_ndcg_at_k(recommended_items, relevant_with_ratings, k)
        ndcg_at_k_scores.append(ndcg)
    
    # Calculate catalog coverage
    catalog_coverage = calculate_coverage(coverage_items, len(env.all_items))
    
    return {
        'avg_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'avg_hit_rate': np.mean(hit_rates),
        'avg_diversity': np.mean(diversity_scores),
        'avg_novelty': np.mean(novelty_scores),
        'catalog_coverage': catalog_coverage,
        f'avg_precision@{k}': np.mean(precision_at_k_scores),
        f'avg_recall@{k}': np.mean(recall_at_k_scores),
        f'avg_ndcg@{k}': np.mean(ndcg_at_k_scores),
        'all_rewards': episode_rewards,
        'all_hit_rates': hit_rates,
        'all_diversity': diversity_scores,
        'all_novelty': novelty_scores,
        f'all_precision@{k}': precision_at_k_scores,
        f'all_recall@{k}': recall_at_k_scores,
        f'all_ndcg@{k}': ndcg_at_k_scores
    }


if __name__ == "__main__":
    # Example usage
    print("Enhanced Evaluation Metrics Module")
    print("=" * 50)
    
    # Example: Calculate diversity
    items = [1, 2, 3, 3, 4, 5, 5, 5]
    diversity = calculate_diversity(items)
    print(f"\nDiversity of {items}: {diversity:.3f}")
    
    # Example: Calculate novelty
    popularity = {1: 100, 2: 50, 3: 200, 4: 10, 5: 300}
    total = sum(popularity.values())
    novelty = calculate_novelty([4, 5], popularity, total)
    print(f"Novelty of recommending items [4, 5]: {novelty:.3f}")
    
    # Example: Calculate precision@5
    recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    relevant = {2, 4, 5, 8}
    precision = calculate_precision_at_k(recommended, relevant, k=5)
    print(f"Precision@5: {precision:.3f}")
    
    # Example: Calculate NDCG@5
    relevant_ratings = {2: 5, 4: 4, 5: 3, 8: 5}
    ndcg = calculate_ndcg_at_k(recommended, relevant_ratings, k=5)
    print(f"NDCG@5: {ndcg:.3f}")
