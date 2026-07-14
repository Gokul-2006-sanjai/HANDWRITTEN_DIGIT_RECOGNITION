import pygame
import sys
import numpy as np
import cv2
from pygame.locals import *
from tensorflow.keras.models import load_model

WINDOW_WIDTH, WINDOW_HEIGHT = 640, 480
WHITE, BLACK, RED = (255, 255, 255), (0, 0, 0), (255, 0, 0)
BOUNDARY_INC = 15
BRUSH_RADIUS = 10

MODEL = load_model("bestmodel.h5")
LABELS = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four",
          5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}

pygame.init()
DISPLAYSURF = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Handwritten Digit Recognition")
FONT = pygame.font.SysFont("Arial", 32)
DISPLAYSURF.fill(BLACK)

is_writing = False
number_x, number_y = [], []
last_pos = None
running = True


def preprocess_for_model(surface, x0, x1, y0, y1):
    """Crop -> denoise/threshold -> aspect-ratio-safe resize to 20x20 ->
    center by mass in 28x28 -> normalize. Mirrors MNIST's own preprocessing."""
    img = pygame.surfarray.array3d(surface)[x0:x1, y0:y1]
    img = np.transpose(img, (1, 0, 2))

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    coords = cv2.findNonZero(binary)
    if coords is None:
        return np.zeros((1, 28, 28, 1), dtype="float32")

    x, y, w, h = cv2.boundingRect(coords)
    digit = binary[y:y + h, x:x + w]

    if w > h:
        new_w, new_h = 20, max(1, round(h * 20.0 / w))
    else:
        new_h, new_w = 20, max(1, round(w * 20.0 / h))
    digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    xo, yo = (28 - new_w) // 2, (28 - new_h) // 2
    canvas[yo:yo + new_h, xo:xo + new_w] = digit_resized

    ys, xs = np.nonzero(canvas)
    if len(xs):
        shift_x, shift_y = round(14 - xs.mean()), round(14 - ys.mean())
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (28, 28), borderValue=0)

    return (canvas.astype("float32") / 255.0).reshape(1, 28, 28, 1)


while running:
    for event in pygame.event.get():
        if event.type == QUIT:
            pygame.quit()
            sys.exit()

        if event.type == MOUSEBUTTONDOWN:
            is_writing = True
            last_pos = event.pos

        elif event.type == MOUSEMOTION and is_writing:
            x, y = event.pos
            if last_pos:
                pygame.draw.line(DISPLAYSURF, WHITE, last_pos, (x, y), BRUSH_RADIUS * 2)
            pygame.draw.circle(DISPLAYSURF, WHITE, (x, y), BRUSH_RADIUS, 0)
            last_pos = (x, y)
            number_x.append(x)
            number_y.append(y)

        elif event.type == MOUSEBUTTONUP:
            is_writing, last_pos = False, None
            if number_x and number_y:
                x0 = max(min(number_x) - BOUNDARY_INC, 0)
                x1 = min(max(number_x) + BOUNDARY_INC, WINDOW_WIDTH)
                y0 = max(min(number_y) - BOUNDARY_INC, 0)
                y1 = min(max(number_y) + BOUNDARY_INC, WINDOW_HEIGHT)
                number_x, number_y = [], []

                image = preprocess_for_model(DISPLAYSURF, x0, x1, y0, y1)
                prediction = MODEL.predict(image, verbose=0)
                predicted_digit = np.argmax(prediction)
                confidence = np.max(prediction) * 100

                pygame.draw.rect(DISPLAYSURF, BLACK, (0, 0, 300, 50))
                text = FONT.render(f"{LABELS[predicted_digit]} ({confidence:.2f}%)", True, RED)
                DISPLAYSURF.blit(text, (10, 10))

        elif event.type == KEYDOWN:
            if event.key == K_n:
                DISPLAYSURF.fill(BLACK)
            elif event.key == K_ESCAPE:
                running = False

    pygame.display.update()

pygame.quit()
sys.exit()