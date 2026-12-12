import torch

def deg2rad(deg):
    return deg * torch.pi / 180

def rad2deg(rad):
    return rad * 180 / torch.pi

def delta_e_2000(lab_a, lab_b):
    """
    A new, clean, and simple implementation of the CIEDE2000 formula,
    built from first principles and incorporating all learned stability fixes.
    """
    epsilon = 1e-12
    kL, kC, kH = 1.0, 1.0, 1.0

    # Permute to [B, H, W, C] for easier channel-wise operations
    lab_a = lab_a.permute(0, 2, 3, 1)
    lab_b = lab_b.permute(0, 2, 3, 1)

    L1, a1, b1 = lab_a[..., 0], lab_a[..., 1], lab_a[..., 2]
    L2, a2, b2 = lab_b[..., 0], lab_b[..., 1], lab_b[..., 2]

    # --- Step 1: Calculate Chroma ---
    C1 = torch.sqrt(a1**2 + b1**2 + epsilon)
    C2 = torch.sqrt(a2**2 + b2**2 + epsilon)

    # --- Step 2: Intermediate values for hue calculation ---
    C_bar = (C1 + C2) / 2
    C_bar_pow7 = C_bar.pow(7)
    term = C_bar_pow7 / (C_bar_pow7 + 25**7)
    G = 0.5 * (1 - torch.sqrt(term + epsilon))

    a1_prime = (1 + G) * a1
    a2_prime = (1 + G) * a2

    C1_prime = torch.sqrt(a1_prime**2 + b1**2 + epsilon)
    C2_prime = torch.sqrt(a2_prime**2 + b2**2 + epsilon)
    C_bar_prime = (C1_prime + C2_prime) / 2

    # --- Step 3: Hue Calculation with "Safe atan2" ---
    achromatic_mask1 = (a1.abs() < epsilon) & (b1.abs() < epsilon)
    achromatic_mask2 = (a2.abs() < epsilon) & (b2.abs() < epsilon)

    safe_a1_prime = torch.where(achromatic_mask1, torch.ones_like(a1_prime), a1_prime)
    safe_b1 = torch.where(achromatic_mask1, torch.zeros_like(b1), b1)
    safe_a2_prime = torch.where(achromatic_mask2, torch.ones_like(a2_prime), a2_prime)
    safe_b2 = torch.where(achromatic_mask2, torch.zeros_like(b2), b2)
    
    h1_prime_rad = torch.atan2(safe_b1, safe_a1_prime)
    h2_prime_rad = torch.atan2(safe_b2, safe_a2_prime)

    h1_prime = rad2deg(h1_prime_rad)
    h2_prime = rad2deg(h2_prime_rad)
    h1_prime += (h1_prime < 0) * 360
    h2_prime += (h2_prime < 0) * 360

    # --- Step 4: Calculate Deltas ---
    delta_L_prime = L2 - L1
    delta_C_prime = C2_prime - C1_prime
    
    h_diff = h2_prime - h1_prime
    delta_h_prime = h_diff.clone()
    delta_h_prime[h_diff > 180] -= 360
    delta_h_prime[h_diff < -180] += 360
    delta_h_prime[(C1 * C2) < epsilon] = 0
    
    Delta_H_prime = 2 * torch.sqrt(torch.clamp(C1_prime * C2_prime, min=0) + epsilon) * torch.sin(deg2rad(delta_h_prime / 2))

    # --- Step 5: Calculate CIEDE2000 Weighting Functions ---
    L_bar_prime = (L1 + L2) / 2

    h_bar_prime = h1_prime + h2_prime
    h_bar_prime[torch.abs(h_diff) > 180] += 360
    h_bar_prime /= 2
    h_bar_prime[(C1 * C2) < epsilon] = h1_prime[(C1 * C2) < epsilon] + h2_prime[(C1 * C2) < epsilon]

    T = (1 - 0.17 * torch.cos(deg2rad(h_bar_prime - 30)) +
         0.24 * torch.cos(deg2rad(2 * h_bar_prime)) +
         0.32 * torch.cos(deg2rad(3 * h_bar_prime + 6)) -
         0.20 * torch.cos(deg2rad(4 * h_bar_prime - 63)))

    L_bar_minus_50_sq = (L_bar_prime - 50)**2
    S_L = 1 + (0.015 * L_bar_minus_50_sq) / (torch.sqrt(20 + L_bar_minus_50_sq + epsilon))
    S_C = 1 + 0.045 * C_bar_prime
    S_H = 1 + 0.015 * C_bar_prime * T
    
    C_bar_prime_pow7 = C_bar_prime.pow(7)
    term_rc = C_bar_prime_pow7 / (C_bar_prime_pow7 + 25**7)
    R_C = 2 * torch.sqrt(term_rc + epsilon)
    
    delta_theta = 30 * torch.exp(-(((h_bar_prime - 275) / 25)**2))
    R_T = -torch.sin(deg2rad(2 * delta_theta)) * R_C

    # --- Final Calculation ---
    delta_L_term = delta_L_prime / (kL * S_L)
    delta_C_term = delta_C_prime / (kC * S_C)
    delta_H_term = Delta_H_prime / (kH * S_H)

    delta_E_sq = (delta_L_term**2 +
                  delta_C_term**2 +
                  delta_H_term**2 +
                  R_T * delta_C_term * delta_H_term)

    delta_e = torch.sqrt(torch.clamp(delta_E_sq, min=0) + epsilon)

    # Permute back to [B, C, H, W]
    return delta_e.unsqueeze(-1).permute(0, 3, 1, 2)
