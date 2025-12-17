# Uses Q-learning to train an agent to play Connect 4 against the player.

import numpy as np
import pygame
import sys

class Connect4Board:
    ROWS = 6
    COLS = 7

    def __init__(self):
        self.board = np.zeros((self.ROWS, self.COLS), dtype=int)

    def drop_piece(self, col, piece):
        for row in range(self.ROWS):  # Changed from range(self.ROWS-1, -1, -1)
            if self.board[row][col] == 0:
                self.board[row][col] = piece
                return True
        return False

    def is_winning_move(self, piece):
        # Check horizontal locations for win
        for c in range(self.COLS - 3):
            for r in range(self.ROWS):
                if all(self.board[r][c+i] == piece for i in range(4)):
                    return True

        # Check vertical locations for win
        for c in range(self.COLS):
            for r in range(self.ROWS - 3):
                if all(self.board[r+i][c] == piece for i in range(4)):
                    return True

        # Check positively sloped diagonals
        for c in range(self.COLS - 3):
            for r in range(self.ROWS - 3):
                if all(self.board[r+i][c+i] == piece for i in range(4)):
                    return True

        # Check negatively sloped diagonals
        for c in range(self.COLS - 3):
            for r in range(3, self.ROWS):
                if all(self.board[r-i][c+i] == piece for i in range(4)):
                    return True

        return False

    def print_board(self):
        print(np.flip(self.board, 0))
    
    def is_full(self):
        return all(self.board[self.ROWS - 1][c] != 0 for c in range(self.COLS))
    
    def reset_board(self):
        self.board = np.zeros((self.ROWS, self.COLS), dtype=int)

    def get_valid_moves(self):
        return [c for c in range(self.COLS) if self.board[self.ROWS - 1][c] == 0]
    
    def get_board_state(self):
        return self.board.copy()

    def can_opponent_win(self, opponent_piece):
        """Check if opponent can win in one move (has a 3-in-a-row that can be completed)"""
        valid_moves = self.get_valid_moves()
        
        for col in valid_moves:
            # Simulate dropping opponent's piece in this column
            for row in range(self.ROWS):
                if self.board[row][col] == 0:
                    self.board[row][col] = opponent_piece
                    if self.is_winning_move(opponent_piece):
                        self.board[row][col] = 0  # Undo
                        return True, col  # Return True and the winning column
                    self.board[row][col] = 0  # Undo
                    break
        
        return False, -1  # No immediate winning move

    def can_agent_win(self, agent_piece):
        """Check if agent can win in one move"""
        valid_moves = self.get_valid_moves()
        
        for col in valid_moves:
            for row in range(self.ROWS):
                if self.board[row][col] == 0:
                    self.board[row][col] = agent_piece
                    if self.is_winning_move(agent_piece):
                        self.board[row][col] = 0  # Undo
                        return True, col
                    self.board[row][col] = 0  # Undo
                    break
        
        return False, -1

    def can_opponent_win_two_moves_simple(self, opponent_piece, agent_piece):
        """Check if opponent can force a win in two moves (only for high-value columns)"""
        high_value_cols = [3, 2, 4, 1, 5, 0, 6]  # Center-first priority
        
        # Only check if opponent has existing threats in high-value columns
        for col in high_value_cols:
            if col not in self.get_valid_moves():
                continue
                
            # Try opponent's move
            row = self._get_next_open_row(col)
            if row is None:
                continue
            
            self.board[row][col] = opponent_piece
            
            # Count how many ways opponent can win after this move
            winning_moves = 0
            for test_col in self.get_valid_moves():
                test_row = self._get_next_open_row(test_col)
                if test_row is None:
                    continue
                    
                self.board[test_row][test_col] = opponent_piece
                if self.is_winning_move(opponent_piece):
                    winning_moves += 1
                self.board[test_row][test_col] = 0
            
            self.board[row][col] = 0
            
            # If opponent creates 2+ winning threats, it's forced
            if winning_moves >= 2:
                return True, col
        
        return False, -1

    def _get_next_open_row(self, col):
        """Helper: Get the next open row in a column"""
        for row in range(self.ROWS):
            if self.board[row][col] == 0:
                return row
        return None

class QLearningAgent:
    def __init__(self, epsilon=0.1, alpha=0.25, gamma=0.5):
        self.q_table = {}  # state -> [Q(s,a) for each action]
        self.epsilon = epsilon  # exploration rate
        self.alpha = alpha      # learning rate
        self.gamma = gamma      # discount factor
    
    def state_to_key(self, board):
        return board.tobytes()
    
    def get_q_values(self, board):
        key = self.state_to_key(board)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(Connect4Board.COLS)
        return self.q_table[key]
    
    def choose_action(self, board, valid_moves):
        if np.random.random() < self.epsilon:
            return np.random.choice(valid_moves)
        q_vals = self.get_q_values(board)
        valid_q = [(q_vals[m], m) for m in valid_moves]
        return max(valid_q)[1]
    
    def update(self, state, action, reward, next_state, done):
        q_vals = self.get_q_values(state)
        if done:
            target = reward
        else:
            next_q = self.get_q_values(next_state)
            target = reward + self.gamma * np.max(next_q)
        q_vals[action] += self.alpha * (target - q_vals[action])

def count_threats(board, piece):
    threat_count = 0
    # Check horizontal threats
    for r in range(board.ROWS):
        for c in range(board.COLS - 3):
            window = board.board[r, c:c+4]
            if np.count_nonzero(window == piece) == 3 and np.count_nonzero(window == 0) == 1:
                threat_count += 1

    # Check vertical threats
    for c in range(board.COLS):
        for r in range(board.ROWS - 3):
            window = board.board[r:r+4, c]
            if np.count_nonzero(window == piece) == 3 and np.count_nonzero(window == 0) == 1:
                threat_count += 1

    # Check positively sloped diagonal threats
    for r in range(board.ROWS - 3):
        for c in range(board.COLS - 3):
            window = [board.board[r+i][c+i] for i in range(4)]
            if window.count(piece) == 3 and window.count(0) == 1:
                threat_count += 1

    # Check negatively sloped diagonal threats
    for r in range(3, board.ROWS):
        for c in range(board.COLS - 3):
            window = [board.board[r-i][c+i] for i in range(4)]
            if window.count(piece) == 3 and window.count(0) == 1:
                threat_count += 1

    return threat_count

def train_q_learning(episodes=10000):
    agent1 = QLearningAgent(epsilon=0.2, alpha=0.3, gamma=0.7)  # Player 1 (more defensive and explorative)
    agent2 = QLearningAgent(epsilon=0.1, alpha=0.25, gamma=0.4)  # Player 2 (more aggressive)
    board = Connect4Board()
    
    wins = [0, 0, 0]  # [agent1, agent2, draws]
    
    for ep in range(episodes):
        board.reset_board()
        history1 = []
        history2 = []
        
        while True:
            # Agent 1's turn
            state1 = board.get_board_state()
            valid = board.get_valid_moves()
            if not valid:
                for state, action in history1:
                    agent1.update(state, action, 0, board.get_board_state(), True)
                for state, action in history2:
                    agent2.update(state, action, 0, board.get_board_state(), True)
                wins[2] += 1
                break
            
            action1 = agent1.choose_action(state1, valid)
            history1.append((state1, action1))
            board.drop_piece(action1, 1)
            
            if board.is_winning_move(1):
                for state, action in history1:
                    agent1.update(state, action, 1, board.get_board_state(), True)
                for state, action in history2:
                    agent2.update(state, action, -1, board.get_board_state(), True)
                wins[0] += 1
                break
            
            if board.is_full():
                for state, action in history1:
                    agent1.update(state, action, 0, board.get_board_state(), True)
                for state, action in history2:
                    agent2.update(state, action, 0, board.get_board_state(), True)
                wins[2] += 1
                break
            
            # Check if agent1 allowed opponent to win
            can_win, win_col = board.can_opponent_win(2)
            if can_win and action1 != win_col:
                prev_state, prev_action = history1[-1]
                agent1.update(prev_state, prev_action, -1, board.get_board_state(), False)
            elif can_win and action1 == win_col:
                prev_state, prev_action = history1[-1]
                agent1.update(prev_state, prev_action, 1, board.get_board_state(), False)
            
            # Agent 2's turn
            state2 = board.get_board_state()
            valid = board.get_valid_moves()
            if not valid:
                for state, action in history1:
                    agent1.update(state, action, 0, board.get_board_state(), True)
                for state, action in history2:
                    agent2.update(state, action, 0, board.get_board_state(), True)
                wins[2] += 1
                break
            
            # Agent2 checks: Can I win? Should I block?
            can_win2, win_col2 = board.can_agent_win(2)
            can_opponent_win, block_col = board.can_opponent_win(1)
            
            # Prefer winning, then blocking, then normal choice
            if can_win2:
                action2 = win_col2
                reward2 = 1.5
            elif can_opponent_win:
                action2 = block_col
                reward2 = 0.8  # Blocking is good
            else:
                action2 = agent2.choose_action(state2, valid)
                reward2 = None  # Determine reward based on outcome
            
            history2.append((state2, action2))
            board.drop_piece(action2, 2)
            
            # Give intermediate reward if we had one
            if reward2 is not None:
                agent2.update(state2, action2, reward2, board.get_board_state(), False)
            
            if board.is_winning_move(2):
                for state, action in history1:
                    agent1.update(state, action, -1, board.get_board_state(), True)
                for state, action in history2:
                    agent2.update(state, action, 1, board.get_board_state(), True)
                wins[1] += 1
                break
            
            if board.is_full():
                for state, action in history1:
                    agent1.update(state, action, 0, board.get_board_state(), True)
                for state, action in history2:
                    agent2.update(state, action, 0, board.get_board_state(), True)
                wins[2] += 1
                break
        
        if (ep + 1) % 1000 == 0:
            print(f"Episode {ep+1}: Agent1 wins: {wins[0]}, Agent2 wins: {wins[1]}, Draws: {wins[2]}")
            wins = [0, 0, 0]
    
    return agent1

class Connect4GUI:
    def __init__(self, board):
        pygame.init()
        self.board = board
        self.SQUARESIZE = 100
        self.width = self.board.COLS * self.SQUARESIZE
        self.height = (self.board.ROWS + 1) * self.SQUARESIZE
        self.size = (self.width, self.height)
        self.RADIUS = int(self.SQUARESIZE / 2 - 5)
        
        self.screen = pygame.display.set_mode(self.size)
        pygame.display.set_caption('Connect 4 AI')
        
        self.BLUE = (0, 0, 255)
        self.BLACK = (0, 0, 0)
        self.RED = (255, 0, 0)
        self.YELLOW = (255, 255, 0)
        
    def draw_board(self):
        for c in range(self.board.COLS):
            for r in range(self.board.ROWS):
                pygame.draw.rect(self.screen, self.BLUE, 
                               (c * self.SQUARESIZE, 
                                (r + 1) * self.SQUARESIZE, 
                                self.SQUARESIZE, 
                                self.SQUARESIZE))
                pygame.draw.circle(self.screen, self.BLACK, 
                                 (int(c * self.SQUARESIZE + self.SQUARESIZE / 2), 
                                  int((r + 1) * self.SQUARESIZE + self.SQUARESIZE / 2)), 
                                 self.RADIUS)
        
        for c in range(self.board.COLS):
            for r in range(self.board.ROWS):
                if self.board.board[r][c] == 1:
                    # Draw at flipped row position
                    draw_row = self.board.ROWS - 1 - r
                    pygame.draw.circle(self.screen, self.RED, 
                                     (int(c * self.SQUARESIZE + self.SQUARESIZE / 2), 
                                      int((draw_row + 1) * self.SQUARESIZE + self.SQUARESIZE / 2)), 
                                     self.RADIUS)
                elif self.board.board[r][c] == 2:
                    # Draw at flipped row position
                    draw_row = self.board.ROWS - 1 - r
                    pygame.draw.circle(self.screen, self.YELLOW, 
                                     (int(c * self.SQUARESIZE + self.SQUARESIZE / 2), 
                                      int((draw_row + 1) * self.SQUARESIZE + self.SQUARESIZE / 2)), 
                                     self.RADIUS)
        pygame.display.update()
    
    def show_message(self, text):
        font = pygame.font.SysFont("monospace", 75)
        label = font.render(text, 1, self.RED)
        self.screen.blit(label, (40, 10))
        pygame.display.update()

# Replace play_game function with this GUI version
def play_game_gui(agent, delay=500):
    while True:  # Outer loop for replays
        board = Connect4Board()
        gui = Connect4GUI(board)
        board.reset_board()
        state = board.get_board_state()
        game_over = False
        turn = 0  # 0 = human (yellow), 1 = AI (red)
        
        gui.draw_board()
        
        while not game_over:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                
                # Human player clicks to drop piece
                if event.type == pygame.MOUSEBUTTONDOWN and turn == 0:
                    posx = event.pos[0]
                    col = int(posx // gui.SQUARESIZE)
                    
                    valid = board.get_valid_moves()
                    if col in valid:
                        board.drop_piece(col, 2)  # Human is player 2 (yellow)
                        gui.draw_board()
                        
                        if board.is_winning_move(2):
                            gui.show_message("You Win!")
                            pygame.time.wait(2000)
                            game_over = True
                            break
                            
                        if board.is_full():
                            gui.show_message("Draw!")
                            pygame.time.wait(2000)
                            game_over = True
                            break
                        
                        turn = 1
                        state = board.get_board_state()
        
            # AI turn (with blocking/winning logic)
            if turn == 1 and not game_over:
                pygame.time.wait(delay)
                
                valid = board.get_valid_moves()
                if not valid:
                    gui.show_message("Draw!")
                    pygame.time.wait(2000)
                    game_over = True
                    break
                
                # AI checks: Can I win? Should I block immediate? Should I block 2-move (high-value only)?
                can_win_ai, win_col = board.can_agent_win(1)
                can_opponent_win, block_col = board.can_opponent_win(2)
                
                # Priority: Win > Block immediate > Check 2-move if no immediate threat
                if can_win_ai:
                    action = win_col
                elif can_opponent_win:
                    action = block_col
                else:
                    # Only check 2-move ahead if no immediate threats
                    can_opponent_win_two, block_col_two = board.can_opponent_win_two_moves_simple(2, 1)
                    if can_opponent_win_two:
                        action = block_col_two
                    else:
                        action = agent.choose_action(state, valid)
                
                board.drop_piece(action, 1)  # AI is player 1 (red)
                gui.draw_board()
                
                if board.is_winning_move(1):
                    gui.show_message("AI Wins!")
                    pygame.time.wait(2000)
                    game_over = True
                    break
                    
                if board.is_full():
                    gui.show_message("Draw!")
                    pygame.time.wait(2000)
                    game_over = True
                    break
                
                turn = 0
                state = board.get_board_state()
        
        # Show replay prompt
        replay = show_replay_prompt(gui)
        if not replay:
            pygame.quit()
            return

def show_replay_prompt(gui):
    """Show replay prompt and return True if user wants to replay"""
    font = pygame.font.SysFont("monospace", 40)
    prompt = font.render("Play Again? Y/N", 1, (255, 255, 255))
    gui.screen.fill((0, 0, 0), (0, 0, gui.width, gui.SQUARESIZE))
    gui.screen.blit(prompt, (gui.width // 2 - 150, 20))
    pygame.display.update()
    
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_y:
                    return True
                elif event.key == pygame.K_n:
                    return False
    return False

# Update main section
if __name__ == "__main__":
    print("Training agent...")
    trained_agent = train_q_learning(episodes=30000)
    print("Training complete! Starting game...")
    play_game_gui(trained_agent, delay=500)  # 500ms delay between moves




