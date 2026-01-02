import matplotlib.pyplot as plt

def plot_rewards(reward_list, title="Training Reward"):
    plt.figure(figsize=(10, 5))
    plt.plot(reward_list)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(title)
    plt.grid(True)
    plt.show()
