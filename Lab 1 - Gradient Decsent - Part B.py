# The Task
#
# Using slide 14 (from “Gradient Descent SlidesFile”) as guidance, maximize the function z = -(2x - y + 1)**2
# starting from (0,0).
#
# Use your intuition on how many iterations to run and what learning rate to use.
#
# Include the screenshots of your entire code and your entire output.
#
# You don’t need to use Theano for this part. (20%)
def z(x, y):
    return -(2*x - y + 1) ** 2

def dz_dx(x, y):
    return -8*x + 4*y - 4

def dz_dy(x, y):
    return 2 * (2*x - y + 1)

x = y = 0 # Initial Point
r = 0.05 # Learning Rate

print(x, y, z(x, y))

for _ in range(20):
    x_derivative = dz_dx(x, y)
    y_derivative = dz_dy(x, y)

    x = x + r * x_derivative
    y = y + r * y_derivative

    print(x, y, z(x, y))