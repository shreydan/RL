import pygame
import numpy as np
import math
from types import SimpleNamespace
import random
from collections import deque

# utils


def rotate(x,y, deg):
    """
        x     y
    X   cos  -sin
    Y   sin   cos
    """
    theta = math.radians(deg)
    X = x * math.cos(theta) - y * math.sin(theta)
    Y = x * math.sin(theta) + y * math.cos(theta)
    return X,Y

def dist(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    return math.sqrt((x2-x1)**2 + (y2-y1)**2)

def generate_track(Cx, Cy, N=300):

    base_radius = 400
    p1 = random.uniform(0, 2 * math.pi)
    p2 = random.uniform(0, 2 * math.pi)
    p3 = random.uniform(0, 2 * math.pi)

    points = []

    for i in range(N):

        theta = (2 * math.pi * i) / N

        radius = (
            base_radius
            + 80 * math.sin(2 * theta + p1)
            + 50 * math.sin(3 * theta + p2)
            + 50 * math.sin(5 * theta + p3)
        )

        x = Cx + radius * math.cos(theta)
        y = Cy + radius * math.sin(theta)

        points.append((x, y))
        
    return points

class Car2DEnv:
    def __init__(self, render_mode='view'):

        pygame.init()

        self.W,self.H = 1400, 1400
        self.Cx, self.Cy = self.W//2, self.H//2
        self.clock = pygame.time.Clock()
        self.dt = 1/60
        self.running = True

        self.sensor_angles = [
            0,      # front
            45,     # front-right
            90,     # right
            135,    # rear-right
            180,    # rear
            225,    # rear-left
            270,    # left
            315,    # front-left
        ]
        self.sensor_range = 200

        # RL ENV SPECIFIC
        self.render_mode = render_mode
        self.frame_skip = 4 if self.render_mode == 'rl' else 1
        self.stack_size = 8

        if self.render_mode == 'view':
            self.screen = pygame.display.set_mode((self.W,self.H))
            pygame.display.set_caption('CAR 2D')

    def reset(self, track=None):

        if track is not None:
            self.track = track
        else:
            self.track = generate_track(self.Cx, self.Cy)

        self.build_track()

        self.car = SimpleNamespace(
            x=self.Cx,
            y=self.Cy,
            width=50,
            length=80,
            wheel_w=10,
            wheel_h=15,
            heading=0,    # degrees, 0 = facing up
            speed=0,
            friction=0.1,
            steering=0,
            wheelbase=70,
            MAX_STEER=30,
            ACCEL=0.05,
            front_axle=(0,-60),
            rear_axle=(0,60),
            prev_track_idx=0,
            curr_track_idx=0,
            prev_x=self.Cx,
            prev_y=self.Cy
        )

        self.spawn_car()

        self.rewards = SimpleNamespace(
            progress_reward = 0
        )
        self.step_count = 0
        self.max_steps = 25000

        self.state_stack = deque(maxlen=self.stack_size)
        for _ in range(self.stack_size):
            self.state_stack.append(self.get_sensor_readings())


    @property
    def state(self):
        return np.vstack(self.state_stack).astype(np.float32)


    def get_car_surface_and_rect(self):
        car_surface = pygame.Surface((self.car.width, self.car.length), pygame.SRCALPHA)
        pygame.draw.rect(
            car_surface,
            (255, 0, 0),
            car_surface.get_rect(),
            border_top_left_radius=15,
            border_top_right_radius=15,
            border_bottom_left_radius=10,
            border_bottom_right_radius=10
        )
        rotated = pygame.transform.rotate(car_surface, -self.car.heading)
        return rotated, rotated.get_rect(center=(self.car.x, self.car.y))

    def check_collision(self):
        car_surf, car_rect = self.get_car_surface_and_rect()
        car_mask = pygame.mask.from_surface(car_surf)
        offset = (car_rect.left, car_rect.top)
        return self.off_road_mask.overlap(car_mask, offset) is not None

    def update_car(self, steer, throttle):
        """
        bictyle model:

        heading_rate = (v/L) * tan(delta)
        v = speed
        L = wheelbase
        delta = steering angle
        """

        self.car.steering = steer * self.car.MAX_STEER
        if throttle > 0:
            self.car.speed += self.car.ACCEL

        elif throttle < 0:
            self.car.speed -= (self.car.ACCEL*2) # braking power

        else:
            # natural slowing
            if self.car.speed > 0:
                self.car.speed -= self.car.friction
                self.car.speed = max(0, self.car.speed)

            elif self.car.speed < 0:
                self.car.speed += self.car.friction
                self.car.speed = min(0, self.car.speed)

        self.car.speed = max(-2.0, min(self.car.speed, 5.0))

        theta = math.radians(self.car.heading)
        delta = math.radians(self.car.steering)

        heading_rate = (self.car.speed / self.car.wheelbase) * math.tan(delta)
        self.car.heading += math.degrees(heading_rate)

        # get positions as per track
        track_points = self.track
        self.car.prev_track_idx = self.car.curr_track_idx

        self.car.prev_x = self.car.x
        self.car.prev_y = self.car.y
        self.car.x += self.car.speed * math.sin(theta)
        self.car.y -= self.car.speed * math.cos(theta)

        self.car.curr_track_idx = np.argmin([dist((self.car.x, self.car.y), p2) for p2 in track_points])

    def draw_car(self):
        car_surface, car_rect = self.get_car_surface_and_rect()

        wheel = pygame.Surface(
            (self.car.wheel_w, self.car.wheel_h),
            pygame.SRCALPHA,
            
        )
        pygame.draw.rect(
            wheel,
            (0,0,0),
            wheel.get_rect(),
            border_top_left_radius=5,
            border_top_right_radius=5,
            border_bottom_left_radius=5,
            border_bottom_right_radius=5
        )

        wheel_Cx = self.car.width * 0.5 + 2
        wheel_Cy = (self.car.wheelbase / 2) - 4
        wheel_offsets = {
            'FL': (-wheel_Cx, -wheel_Cy),
            'FR': (wheel_Cx, -wheel_Cy),
            'RL': (-wheel_Cx, wheel_Cy),
            'RR': (wheel_Cx, wheel_Cy)
        }

        for wheel_name, (ox, oy) in wheel_offsets.items():
            rx, ry = rotate(ox, oy, self.car.heading)
            wx = self.car.x + rx
            wy = self.car.y + ry
            wheel_angle = self.car.heading
            wheel_angle += self.car.steering if 'F' in wheel_name else 0

            wheel_rot = pygame.transform.rotate(wheel, -wheel_angle)
            self.screen.blit(
                wheel_rot,
                wheel_rot.get_rect(center=(wx, wy))
            )

        self.screen.blit(car_surface, car_rect)

    def build_track(self):

        ROAD_WIDTH = 200
        self.total_track_length = 0

        self.track_surface = pygame.Surface(
            (self.W, self.H),
            pygame.SRCALPHA
        )

        self.track_surface.fill((0,0,0,0))

        points = self.track

        for i in range(len(points)):


            p1 = points[i]
            p2 = points[(i + 1) % len(points)]

            self.total_track_length += dist(p1, p2)

            pygame.draw.line(
                self.track_surface,
                (100,100,100),
                p1,
                p2,
                ROAD_WIDTH
            )

        radius = ROAD_WIDTH // 2

        for x, y in points:

            pygame.draw.circle(
                self.track_surface,
                (100,100,100),
                (int(x), int(y)),
                radius
            )

        self.track_mask = pygame.mask.from_surface(
            self.track_surface
        )

        self.off_road_mask = pygame.mask.Mask((self.W, self.H))
        self.off_road_mask.fill()
        self.off_road_mask.erase(self.track_mask, (0, 0))

    def draw_track(self):
        # for i,(x, y) in enumerate(self.track):
        #     if i%10 == 0:
        #         pygame.draw.circle(
        #             self.track_surface,
        #             (255,0,0),
        #             (int(x), int(y)),
        #             10
        #         )
        self.screen.blit(
            self.track_surface,
            (0,0)
        )

    def spawn_car(self):

        self.car.speed = 0
        self.car.steering = 0
        # idx = np.random.randint(len(self.track))
        idx = 0 # spawn at the same place everytime for parallel envs
        prev = self.track[(idx-1)%len(self.track)]
        nex = self.track[(idx+1)%len(self.track)]
        x,y = self.track[idx]

        tx = nex[0] - prev[0]
        ty = nex[1] - prev[1]

        heading = math.degrees(math.atan2(tx,-ty))

        self.car.x = x
        self.car.y = y
        self.car.prev_x = x
        self.car.prev_y = y
        self.car.heading = heading

    def draw_sensors(self, sensor_readings):

        for sensor_value, angle_offset in zip(sensor_readings.tolist(), self.sensor_angles):

            sensor_abs = self.sensor_range * sensor_value

            ray_heading = self.car.heading + angle_offset
            theta = math.radians(ray_heading)
        

            end_x = self.car.x + sensor_abs * math.sin(theta)
            end_y = self.car.y - sensor_abs * math.cos(theta)

            pygame.draw.line(
                self.screen,
                (0,255,0),
                (self.car.x, self.car.y),
                (end_x, end_y),
                5
            )

    def cast_ray(self, angle_offset):
        ray_heading = self.car.heading + angle_offset
        theta = math.radians(ray_heading)
        
        for dist in range(1, self.sensor_range, 4):
            x = int(self.car.x + dist * math.sin(theta))
            y = int(self.car.y - dist * math.cos(theta))
            
            if not (0 <= x < self.W and 0 <= y < self.H):
                return dist / self.sensor_range
            
            if self.track_mask.get_at((x, y)) == 0:
                return dist / self.sensor_range
        
        return 1.0

    def get_sensor_readings(self):
        rays = np.array([self.cast_ray(a) for a in self.sensor_angles], dtype=np.float32)
        speed_norm = np.float32(self.car.speed / 5.0)
        return np.append(rays, speed_norm)

    def manual_control(self,):
        if self.render_mode == 'view':
            pygame.event.pump()

        keys = pygame.key.get_pressed()
        throttle = 0
        steer = 0

        if keys[pygame.K_w]:
            throttle = 1
        if keys[pygame.K_s]:
            throttle = -1
        if keys[pygame.K_a]:
            steer = -1
        if keys[pygame.K_d]:
            steer = 1

        return steer, throttle

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

    def render(self):
        self.clock.tick(60)
        self.screen.fill((200,200,200))
        self.draw_track()
        # sensor_readings = self.get_sensor_readings()
        # self.draw_sensors(sensor_readings)
        self.draw_car()
        pygame.display.flip()

    def run(self):
        while self.running:
            self.handle_events()
            self.render()
            
        pygame.quit()

    def calculate_reward(self, collision, lap_complete, forward_progress):
        # 1. Scale progress by a constant pixel multiplier so it's meaningful
        # If the car moves 5 pixels forward, it gets +0.1 points
        progress_reward = (forward_progress / 50.0) 

        if progress_reward < 0:
            progress_reward = progress_reward * 0.5

        # 2. Keep the Proximity Penalty sane so it doesn't overpower progress
        sensors = self.get_sensor_readings()
        closest_wall = np.min(sensors) 
        proximity_penalty = 0.0
        if closest_wall < 0.2: # Only penalize if dangerously close (under 40 pixels)
            proximity_penalty = (0.2 - closest_wall) * 0.1
            
        step_reward = progress_reward - proximity_penalty + 0.015 # stay alive

        # Track full track completion percentage separately
        self.rewards.progress_reward += (forward_progress / self.total_track_length)

        # 3. Handle terminal states cleanly (handled directly in step now)
        return step_reward

    def step(self, action):
        steer, throttle = action
        total_step_reward = 0.0
        terminated = False
        self.step_count += 1
        
        for _ in range(self.frame_skip):
            self.update_car(steer, throttle)
            
            # Calculate actual frame progress displacement
            idx = self.car.curr_track_idx
            next_idx = (idx + 1) % len(self.track)
            p1 = self.track[idx]
            p2 = self.track[next_idx]
            track_dx, track_dy = p2[0] - p1[0], p2[1] - p1[1]
            segment_len = math.sqrt(track_dx**2 + track_dy**2) + 1e-6
            
            car_dx = self.car.x - self.car.prev_x
            car_dy = self.car.y - self.car.prev_y
            forward_progress = (car_dx * (track_dx / segment_len)) + (car_dy * (track_dy / segment_len))

            collision = self.check_collision()
            lap_complete = self.rewards.progress_reward >= 1.0
            
            # Accumulate normal driving step rewards
            total_step_reward += self.calculate_reward(collision, lap_complete, forward_progress)

            if collision:
                total_step_reward -= 3.0
                terminated = True
                break
            elif lap_complete:
                total_step_reward += 10.0
                terminated = True
                break
            elif self.step_count >= self.max_steps:
                terminated = True
                break
            
            if self.render_mode == 'view':
                self.render()

        next_state = self.get_sensor_readings()
        self.state_stack.append(next_state)

        return self.state, float(total_step_reward), terminated
    

if __name__ == '__main__':
    # env = Car2DEnv(render_mode='rl')
    # env.reset
    # for _ in range(100):
    #     steer = np.clip(np.random.rand(),-1,1)
    #     throttle = np.random.rand()
    #     obs, reward, done = env.step((steer, throttle))
    #     print(obs.shape, reward)
    #     if done:
    #         break
    # env.run()

    env = Car2DEnv(render_mode='view')
    env.reset()
    running = True
    while running:
        # 1. Handle regular window close events (clicking the X button)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        # 2. Sample the fresh input configurations 
        steer, throttle = env.manual_control()
        
        # 3. Take the action step
        obs, reward, done = env.step((steer, throttle))
        
        if reward != 0:
            print(f"Step Reward: {reward:.4f} | Accumulated: {env.rewards.progress_reward:.4f}")
            
        if done:
            print("Episode Finished (Crash or Lap Completed)!")
            env.reset()
            
    pygame.quit()