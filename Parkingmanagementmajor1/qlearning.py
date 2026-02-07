# import random
# import numpy as np
# from collections import defaultdict


# STATES = {
#     "AP": ["Vijayawada", "Visakhapatnam", "Guntur", "Tirupati"],
#     "TS": ["Hyderabad", "Warangal", "Nizamabad", "Karimnagar"],
#     "TN": ["Chennai", "Coimbatore", "Madurai", "Trichy"],
#     "KL": ["Kochi", "Trivandrum", "Kozhikode", "Thrissur"],
#     "KA": ["Bengaluru", "Mysuru", "Mangaluru", "Hubli"]
# }

# CATEGORIES = {
#     "Mall": ['Phoenix MarketCity', 'Express Avenue', 'Forum Vijaya Mall', 'VR Mall'],
#     "Cinema": ['Luxe Cinemas', 'PVR Cinemas', 'AGS Cinemas', 'Escape Cinemas'],
#     "Park": ['Marina Beach', 'Elliot Beach', 'Semmozhi Poonga', 'Guindy National Park'],
#     "Shopping": ['T.Nagar', 'Pondy Bazaar', 'Spencer Plaza', 'Citi Centre']
# }

# VEHICLE_TYPES = ["car", "bike", "bicycle", "suv", "truck"]
# DURATIONS = ["1", "2", "4", "8", "12", "24", "weekly", "monthly"]

# SLOTS_PER_LOCATION = 200
# ACTIONS = SLOTS_PER_LOCATION



# def encode_state(state, city, category, location, vehicle, duration, free_slots):
#     return (
#         list(STATES.keys()).index(state),
#         STATES[state].index(city),
#         list(CATEGORIES.keys()).index(category),
#         CATEGORIES[category].index(location),
#         VEHICLE_TYPES.index(vehicle),
#         DURATIONS.index(duration),
#         free_slots
#     )



# Q_table = defaultdict(lambda: np.zeros(ACTIONS))



# alpha = 0.1      # Learning rate
# gamma = 0.95     # Discount factor
# epsilon = 1.0    # Exploration rate
# epsilon_decay = 0.995
# epsilon_min = 0.01
# episodes = 5000





# def choose_action(state):
#     if random.random() < epsilon:
#         return random.randint(0, ACTIONS - 1)
#     return np.argmax(Q_table[state])



# def choose_action(state):
#     if random.random() < epsilon:
#         return random.randint(0, ACTIONS - 1)
#     return np.argmax(Q_table[state])





# for episode in range(episodes):

#     state_name = random.choice(list(STATES.keys()))
#     city = random.choice(STATES[state_name])
#     category = random.choice(list(CATEGORIES.keys()))
#     location = random.choice(CATEGORIES[category])
#     vehicle = random.choice(VEHICLE_TYPES)
#     duration = random.choice(DURATIONS)

#     free_slots = random.randint(0, SLOTS_PER_LOCATION)

#     current_state = encode_state(
#         state_name, city, category, location, vehicle, duration, free_slots
#     )

#     action = choose_action(current_state)
#     reward = get_reward(free_slots, action)

#     next_free_slots = max(free_slots - 1, 0)
#     next_state = encode_state(
#         state_name, city, category, location, vehicle, duration, next_free_slots
#     )

#     best_future_q = np.max(Q_table[next_state])

#     Q_table[current_state][action] += alpha * (
#         reward + gamma * best_future_q - Q_table[current_state][action]
#     )

#     if epsilon > epsilon_min:
#         epsilon *= epsilon_decay

# print("✅ Q-Learning Training Completed")





import random
import numpy as np
from collections import defaultdict

STATES = {
    "AP": ["Vijayawada", "Visakhapatnam", "Guntur", "Tirupati"],
    "TS": ["Hyderabad", "Warangal", "Nizamabad", "Karimnagar"],
    "TN": ["Chennai", "Coimbatore", "Madurai", "Trichy"],
    "KL": ["Kochi", "Trivandrum", "Kozhikode", "Thrissur"],
    "KA": ["Bengaluru", "Mysuru", "Mangaluru", "Hubli"]
}

CATEGORIES = {
    "Mall": ['Phoenix MarketCity', 'Express Avenue', 'Forum Vijaya Mall', 'VR Mall'],
    "Cinema": ['Luxe Cinemas', 'PVR Cinemas', 'AGS Cinemas', 'Escape Cinemas'],
    "Park": ['Marina Beach', 'Elliot Beach', 'Semmozhi Poonga', 'Guindy National Park'],
    "Shopping": ['T.Nagar', 'Pondy Bazaar', 'Spencer Plaza', 'Citi Centre']
}

VEHICLE_TYPES = ["car", "bike", "bicycle", "suv", "truck"]
DURATIONS = ["1", "2", "4", "8", "12", "24", "weekly", "monthly"]
SLOTS_PER_LOCATION = 200
ACTIONS = SLOTS_PER_LOCATION

def encode_state(state, city, category, location, vehicle, duration, free_slots):
    return (
        list(STATES.keys()).index(state),
        STATES[state].index(city),
        list(CATEGORIES.keys()).index(category),
        CATEGORIES[category].index(location),
        VEHICLE_TYPES.index(vehicle),
        DURATIONS.index(duration),
        free_slots
    )

def get_reward(free_slots, action):
    """
    Reward function for parking slot allocation.
    - Positive reward if slot is available (action < free_slots)
    - Negative reward if trying to assign unavailable slot
    """
    if action < free_slots:
        # Successfully assigned a parking slot
        return 10
    else:
        # Tried to assign a slot that doesn't exist
        return -10

Q_table = defaultdict(lambda: np.zeros(ACTIONS))

alpha = 0.1      # Learning rate
gamma = 0.95     # Discount factor
epsilon = 1.0    # Exploration rate
epsilon_decay = 0.995
epsilon_min = 0.01
episodes = 5000

def choose_action(state):
    if random.random() < epsilon:
        return random.randint(0, ACTIONS - 1)
    return np.argmax(Q_table[state])

# Training loop
for episode in range(episodes):
    state_name = random.choice(list(STATES.keys()))
    city = random.choice(STATES[state_name])
    category = random.choice(list(CATEGORIES.keys()))
    location = random.choice(CATEGORIES[category])
    vehicle = random.choice(VEHICLE_TYPES)
    duration = random.choice(DURATIONS)
    free_slots = random.randint(0, SLOTS_PER_LOCATION)
    
    current_state = encode_state(
        state_name, city, category, location, vehicle, duration, free_slots
    )
    
    action = choose_action(current_state)
    reward = get_reward(free_slots, action)
    
    next_free_slots = max(free_slots - 1, 0)
    next_state = encode_state(
        state_name, city, category, location, vehicle, duration, next_free_slots
    )
    
    best_future_q = np.max(Q_table[next_state])
    Q_table[current_state][action] += alpha * (
        reward + gamma * best_future_q - Q_table[current_state][action]
    )
    
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay
    
    if (episode + 1) % 1000 == 0:
        print(f"Episode {episode + 1}/{episodes}, Epsilon: {epsilon:.4f}")

print("✅ Q-Learning Training Completed")
print(f"Total states explored: {len(Q_table)}")

