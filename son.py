import collections
import collections.abc
collections.MutableMapping = collections.abc.MutableMapping


import socket
import json
import time
import math
import heapq
import numpy as np
from dronekit import connect, VehicleMode, LocationGlobalRelative

# ==============================================================================
# 1. BÖLÜM: GPS VE METRE DÖNÜŞÜM MOTORU (KİNEMATİK KÖPRÜ)
# ==============================================================================

def get_xy_from_latlon(ref_loc, current_lat, current_lon):
    """Gerçek GPS koordinatlarını, algoritmamız için (X, Y) metreye çevirir."""
    dLat = current_lat - ref_loc.lat
    dLon = current_lon - ref_loc.lon
    earth_radius = 6378137.0 # Dünya yarıçapı (metre)
    dNorth = dLat * (math.pi/180) * earth_radius
    dEast = dLon * (math.pi/180) * earth_radius * math.cos(math.pi * ref_loc.lat / 180)
    return dEast, dNorth # X (Doğu), Y (Kuzey)

def get_location_metres(original_location, dNorth, dEast):
    """Algoritmadan çıkan (X, Y) metreyi, Pixhawk'ın uçması için GPS'e geri çevirir."""
    earth_radius = 6378137.0
    dLat = dNorth / earth_radius
    dLon = dEast / (earth_radius * math.cos(math.pi * original_location.lat / 180))
    newlat = original_location.lat + (dLat * 180/math.pi)
    newlon = original_location.lon + (dLon * 180/math.pi)
    return LocationGlobalRelative(newlat, newlon, original_location.alt)

# ==============================================================================
# 2. BÖLÜM: OTONOM KAÇINMA ALGORİTMALARI (A* VE BEZIER)
# ==============================================================================

def heuristic(a, b):
    """A* için kuş uçuşu mesafe (Öklid) tahmini."""
    return math.hypot(b[0] - a[0], b[1] - a[1])

def check_collision(node, obstacles, safety_margin=20):
    """Noktanın herhangi bir dinamik engele (kırmızı alan) çarpıp çarpmadığını denetler."""
    for obs in obstacles:
        dist = math.hypot(node[0] - obs['x'], node[1] - obs['y'])
        if dist <= (obs['r'] + safety_margin): # Yarıçap + 20m güvenlik payı
            return True
    return False

def a_star_algorithm(start, goal, obstacles, grid_size=20):
    """Metre cinsinden sanal düzlemde engelleri aşan en kısa rotayı bulur."""
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}

    # Uçağın gidebileceği 8 yön (İleri, çaprazlar vb.)
    directions = [(grid_size,0), (-grid_size,0), (0,grid_size), (0,-grid_size),
                  (grid_size,grid_size), (-grid_size,grid_size), 
                  (grid_size,-grid_size), (-grid_size,-grid_size)]

    while open_set:
        current = heapq.heappop(open_set)[1]

        # Hedefe yeterince yaklaşıldıysa rotayı oluştur ve bitir
        if heuristic(current, goal) < grid_size:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path

        for dx, dy in directions:
            neighbor = (current[0] + dx, current[1] + dy)
            
            # Engel kontrolü (Çarpışma varsa o yöne gitme)
            if check_collision(neighbor, obstacles):
                continue
                
            tentative_g_score = g_score[current] + math.hypot(dx, dy)

            if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
                
    return None # Yol bulunamadı

def bezier_smoothing(path, num_points=10):
    """Keskin A* köşelerini, uçağın dönüş yarıçapına (R) uygun Bezier yaylarına çevirir."""
    if not path or len(path) < 3:
        return path
        
    path_array = np.array(path)
    # Basit bir 2. Derece Bezier Eğrisi (Matematiksel Yumuşatma)
    t = np.linspace(0, 1, num_points)
    p0 = path_array[0]
    p1 = path_array[len(path)//2] # Tepe noktası
    p2 = path_array[-1]
    
    smooth_path = []
    for i in range(num_points):
        x = (1-t[i])**2 * p0[0] + 2*(1-t[i])*t[i] * p1[0] + t[i]**2 * p2[0]
        y = (1-t[i])**2 * p0[1] + 2*(1-t[i])*t[i] * p1[1] + t[i]**2 * p2[1]
        smooth_path.append((x, y))
        
    return smooth_path

# ==============================================================================
# 3. BÖLÜM: BÜYÜK BİRLEŞME (ANA GÖREV DÖNGÜSÜ)
# ==============================================================================

def lagari_ana_gorev():
    print("[SİSTEM] Lagari İHA Görev Bilgisayarı Başlatılıyor...")
    
    # 1. Otopilot (Pixhawk) Bağlantısı
    try:
        vehicle = connect('/dev/ttyTHS0', wait_ready=True, baud=921600)
        print("[SİSTEM] Uçuş Kontrolcüsüne (Pixhawk) Bağlanıldı.")
    except Exception as e:
        print(f"[HATA] Pixhawk Bağlantısı Başarısız: {e}")
        return

    # 2. Sunucu (Yer İstasyonu) Bağlantısı - UDP Soket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 5005))
    sock.setblocking(False) # Kodun sunucu verisi beklerken kilitlenmesini önler
    print("[SİSTEM] UDP Sunucusu 5005 Portundan Dinleniyor...")

    # Referans Konum ve Yarışma Hedefi (Örnek Koordinatlar)
    home_loc = vehicle.home_location if vehicle.home_location else vehicle.location.global_relative_frame
    HEDEF_X, HEDEF_Y = 1500.0, 1500.0 # Kalkış noktasından 1.5km ilerisi
    
    print("\n--- LAGARİ OTONOM KAÇINMA SİSTEMİ AKTİF ---")

    while True:
        try:
            # A. Uçağın Anlık Durumunu Al
            curr_loc = vehicle.location.global_relative_frame
            c_x, c_y = get_xy_from_latlon(home_loc, curr_loc.lat, curr_loc.lon)

            # B. Sunucudan Yeni Kırmızı Alan (Engel) Geldi mi?
            current_obstacles = []
            try:
                data, _ = sock.recvfrom(2048)
                engeller_raw = json.loads(data.decode('utf-8'))
                
                # Gelen GPS engellerini bizim Metre (X,Y) sistemine çevir
                for obs in engeller_raw:
                    o_x, o_y = get_xy_from_latlon(home_loc, obs['lat'], obs['lon'])
                    current_obstacles.append({'x': o_x, 'y': o_y, 'r': obs['radius']})
            except socket.error:
                pass # Yeni veri gelmediyse eski engellerle/engelsiz devam et
            
            # C. Karar Mekanizması (Sadece GUIDED moddaysa çalışır)
            if vehicle.mode.name == "GUIDED":
                # A* ile keskin rotayı bul
                raw_path = a_star_algorithm((c_x, c_y), (HEDEF_X, HEDEF_Y), current_obstacles)
                
                if raw_path:
                    # Sabit kanat uçağın dönebileceği kavisli rotaya (Bezier) çevir
                    smooth_path = bezier_smoothing(raw_path)
                    
                    # Rotadaki ilk güvenli hedef noktasını al
                    next_wp_x, next_wp_y = smooth_path[1] if len(smooth_path) > 1 else smooth_path[0]
                    
                    # Metreyi uçak için tekrar GPS'e çevir ve gönder
                    target_gps = get_location_metres(home_loc, next_wp_y, next_wp_x)
                    vehicle.simple_goto(target_gps)
                    
                    print(f"[ROTA GÜNCELLENDİ] Hedef: {target_gps.lat:.6f}, {target_gps.lon:.6f} | Engel: {len(current_obstacles)}")
                else:
                    print("[UYARI] Güvenli Rota Bulunamadı! Sürüden ayrılma/Bekleme manevrası yapılıyor.")

        except Exception as e:
            print(f"[DÖNGÜ HATASI] {e}")
            
        time.sleep(0.2) # Döngüyü 5Hz hızında çalıştırarak Jetson'u yormaz

if __name__ == "__main__":
    lagari_ana_gorev()