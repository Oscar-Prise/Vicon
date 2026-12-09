#wait untill jetson sends first data, working 
import socket
import json
import time
import csv
import os
import threading

#impleneting trigger for when to change assistance params

class Mocap_trigger:
    def __init__(self, server_ip, port_number):
        self.server_ip = server_ip
        self.port_number = port_number
        self.client = None

        self.time_sent = 0.0

        # Trigger handling
        self.trigger_received = False
        self.trigger_value = None

        # Logging control
        self.start_logging_received = False

        self.lock = threading.Lock()
        self.running = False

        self.first_data_received = threading.Event()
        self.start_logging_event = threading.Event()
        
        # Vicon timestamp tracking for precise synchronization
        self.latest_vicon_timestamp = None
        self.first_vicon_timestamp = None

        # Every data packet as it arrives, (vicon_timestamp, recv_time,
        # percent_gcR, percent_gcL, copR, copL, Frz, Flz): the control loop only
        # samples the newest one every 10 ms, so packet loss can only be counted
        # here. CoP / force are NaN unless the Vicon PC sends them.
        self.packet_log = []



    def start_client(self):
        self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            print("[CONNECTING] Connecting to server...")
            self.client.connect((self.server_ip, self.port_number))
            print(f"[CONNECTED] Connected to server at {self.server_ip}:{self.port_number}")
        except ConnectionRefusedError:
            print(f"[ERROR] Cannot connect to server at {self.server_ip}:{self.port_number}")
            return

    def stream_data(self):
        try:
            print("[STREAMING] Receiving data from server...")
            buffer = ""
            # log_file = "latency_log.csv"

            # if not os.path.exists(log_file):
            #     with open(log_file, mode='w', newline='') as f:
            #         writer = csv.writer(f)
            #         writer.writerow(["Latency_ms"])

            latencies = []
            self.running = True
            # Wake up every few seconds while nothing arrives, to say why the
            # Jetson is still waiting (nothing sent vs. lines without '\n').
            self.client.settimeout(5.0)
            bytes_total = 0

            while self.running:
                try:
                    chunk = self.client.recv(4096).decode('utf-8')
                except socket.timeout:
                    if buffer:
                        print(f"[WAITING] {bytes_total} bytes received, but no complete line for 5 s: "
                              f"every message must end in '\\n'. Buffer starts with {buffer[:120]!r}")
                    elif bytes_total == 0:
                        print("[WAITING] Connected, but nothing received from the server yet (5 s). "
                              "The Vicon side has not sent START_LOGGING or any data.")
                    else:
                        print("[WAITING] No data from the server for 5 s.")
                    continue
                if not chunk:
                    print("[DISCONNECTED] Server closed the connection.")
                    break
                bytes_total += len(chunk)

                buffer += chunk
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    line = line.strip()
                    
                    # Check for start logging command
                    if line == "START_LOGGING":
                        with self.lock:
                            self.start_logging_received = True
                        self.start_logging_event.set()
                        print("[INFO] Start logging signal received from server!")
                        continue
                    
                    # Check if it's a simple trigger 
                    if line.isdigit():
                        trigger_value = int(line)
                        with self.lock:
                            self.trigger_received = True
                            self.trigger_value = trigger_value
                        
                        # print(f"[TRIGGER RECEIVED] Perturbation trigger: {trigger_value} ({'RIGHT' if trigger_value == 0 else 'LEFT'})")
                        continue
                    
                    # Otherwise, try to parse as JSON data
                    try:
                        data = json.loads(line)
                        self.recv_time = time.time()
                        self.send_time = float(data.get("vicon_timestamp", 0.00))
                        # self.send_copR = float(data.get("copR", 0.00))
                        # self.send_copL = float(data.get("copL", 0.00))
                        # self.send_Frz = float(data.get("Frz", 0.00))
                        # self.send_Flz = float(data.get("Flz", 0.00))
                        self.send_percent_gcR = float(data.get("percent_gcR", 0.00))
                        self.send_percent_gcL = float(data.get("percent_gcL", 0.00))
                        nan = float("nan")
                        self.packet_log.append((self.send_time, self.recv_time,
                                                self.send_percent_gcR, self.send_percent_gcL,
                                                float(data.get("copR", nan)), float(data.get("copL", nan)),
                                                float(data.get("Frz", nan)), float(data.get("Flz", nan))))
                        # print(self.send_copR)

                        with self.lock:
                            self.time_sent = self.send_time
                            
                            # Track Vicon timestamps for precise synchronization
                            self.latest_vicon_timestamp = self.send_time
                            if self.first_vicon_timestamp is None:
                                self.first_vicon_timestamp = self.send_time

                        latency = (self.recv_time - self.send_time) * 1000

                        # with open(log_file, mode='a', newline='') as f:
                        #     writer = csv.writer(f)
                        #     writer.writerow([latency])

                        latencies.append(latency)
                        if len(latencies) > 100:
                            latencies.pop(0)

                        if not self.first_data_received.is_set():
                            print("[INFO] First data received. Proceeding...")
                            self.first_data_received.set()

                    except json.JSONDecodeError:
                        print(f"[ERROR] Failed to parse line as JSON: {line}")
        except Exception as e:
            print(f"[ERROR] Streaming error: {e}")
        finally:
            self.running = False
            self.client.close()
            print("[CLOSED] Connection closed.")


    def check_trigger(self):
        """Check if a trigger was received and return its value. Returns None if no trigger."""
        with self.lock:
            if self.trigger_received:
                trigger = self.trigger_value
                self.trigger_received = False
                self.trigger_value = None
                return trigger
            return None

    def wait_for_start_logging(self):
        """Wait for the server to send the start logging signal"""
        print("[INFO] Waiting for start logging signal from server...")
        self.start_logging_event.wait()
        return True

    def check_start_logging(self):
        """Check if start logging signal was received"""
        with self.lock:
            return self.start_logging_received

    def get_vicon_timestamps(self):
        """Get the latest and first Vicon timestamps for synchronization"""
        with self.lock:
            return self.latest_vicon_timestamp, self.first_vicon_timestamp

    def stop_streaming(self):
        self.running = False
        try:
            self.client.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        self.client.close()
