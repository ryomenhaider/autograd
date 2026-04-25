class Value:

    def __init__(self,data):
        
        self.grad = 0
        self.data = data
    
    def __repr__(self):
        return f'Value(data={self.data}, grad={self.grad})'
    
    def __add__(self, other):
        out = Value(self.data + other.data)
     
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        
        out._backward = _backward
        return out
    
    def __mul__(self, other):
        out = Value(self.data * other.data)

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        
        out._backward = _backward
        return out
    
    def reLU(self):
        out = Value(max(0, self.data))

        def _backward():
            self.grad += (self.data > 0) * out.data

        out._backward = _backward
        return out
        
    def backward():
        pass
    
x = Value(2)
y = Value(3)
z = x + y
print(z)